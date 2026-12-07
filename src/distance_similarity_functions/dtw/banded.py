"""DTW of one query against many candidates at once, inside a Sakoe-Chiba band.

The per-pair DTWs in ``ball_dtw``, ``multi_agent`` and ``interaction`` fill an (n+1, n+1)
table one cell at a time in Python. Ranking an evaluation corpus calls that millions of
times, so the distances also offer ``distances_to(query, candidates)``, built on the
helpers here, which are compiled with Numba:

- ``band_cells(n, window)``: the (i, j) frame pairs DTW can visit, in the order the
  per-pair loop visits them (about 2,600 of the 15,625 for n = 125, window = 10).
- ``banded_dtw(cost, n, window)``: the DTW recursion over precomputed band costs.
- ``grouped_cost_dtw(query, candidates, terms, window, ...)``: computes each band cell's
  frame cost from per-frame features (``CostTerm``) and runs the recursion in the same
  pass, so no (cells x candidates) cost array is built. The three distances use this.
  Candidates sit in the innermost array axis, (n, F, B), so each step works on all of a
  batch's candidates at once (SIMD), keeping only two rows of the DTW table.

Exactness: the arithmetic per value is the same as the per-pair code (same operations
in the same order, float64, Numba's ``fastmath`` off), so results equal the per-pair
distances exactly, not just approximately; the tests check equality. In particular:

- A group's squared differences are summed left to right and then divided by the group
  size, which is what numpy's ``mean`` over 2-4 values does; ``norm`` is the same sum
  without the division.
- The minimum of the three predecessors is taken with comparisons, not ``np.minimum``.
  The two agree except on NaN, so a candidate with any NaN frame cost scores NaN, as
  ``np.minimum`` makes it (a NaN anywhere in the band reaches the final cell).

The compiled kernels are cached on disk (``cache=True``), so only the first run on a
machine pays the compile time (a few seconds).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numba
import numpy as np
from numpy.typing import NDArray

from .threads import MAX_THREADS

# Candidates scored per batch. Each candidate's score is independent, so chunking changes
# no value; it caps the memory of the stacked candidate features per call.
CANDIDATE_CHUNK = 256

TermKind = Literal["rms", "norm", "rms_if_defined"]
# Each kind's code in the compiled kernels, which take integers rather than strings.
RMS, NORM, RMS_IF_DEFINED = 0, 1, 2
KIND_CODES: dict[TermKind, int] = {"rms": RMS, "norm": NORM, "rms_if_defined": RMS_IF_DEFINED}


@dataclass(frozen=True)
class CostTerm:
    """One weighted term of a frame cost, over some feature columns.

    For frames i of the query and j of a candidate, with d the differences on ``columns``:

    - ``"rms"``: ``sqrt(mean(d**2))``.
    - ``"norm"``: ``sqrt(sum(d**2))``, the Euclidean distance.
    - ``"rms_if_defined"``: as ``"rms"``, but where it is NaN (a feature is undefined in
      either frame) the term adds neither cost nor weight for that frame pair.

    The frame cost is ``sum(weight * term) / sum(weight)`` over the terms (plus the
    optional flag-mismatch term of ``grouped_cost_dtw``), accumulated in the order given.
    """

    columns: tuple[int, ...]
    weight: float
    kind: TermKind = "rms"

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("a cost term needs at least one column")
        if self.kind not in KIND_CODES:
            raise ValueError(f"unknown cost term kind {self.kind!r}")


# The kernels' columns, group starts, weights and kind codes: term t reads
# ``columns[starts[t]:starts[t + 1]]``.
CostArrays = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]


def check_term_columns(terms: Sequence[CostTerm], features: int) -> None:
    """Raise unless every column the terms read is one of ``features`` columns."""

    columns = [column for term in terms for column in term.columns]
    if min(columns) < 0 or max(columns) >= features:
        raise ValueError(f"cost term columns must lie in [0, {features}), got {columns}")


def cost_arrays(terms: Sequence[CostTerm]) -> CostArrays:
    """``terms`` as the compiled kernels take them."""

    return (
        np.array([column for term in terms for column in term.columns], dtype=np.int64),
        np.cumsum([0] + [len(term.columns) for term in terms], dtype=np.int64),
        np.array([float(term.weight) for term in terms], dtype=np.float64),
        np.array([KIND_CODES[term.kind] for term in terms], dtype=np.int64),
    )


def flag_arrays(
    query_flags: NDArray[np.bool_] | None,
    candidate_flags: NDArray[np.bool_] | None,
    query_frames: int,
    candidate_frames: int,
    batch: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The flags as the compiled kernels take them, (query_frames,) and (candidate_frames,
    batch): the given ones, checked, or all False."""

    if (query_flags is None) != (candidate_flags is None):
        raise ValueError("give both query_flags and candidate_flags, or neither")
    if query_flags is None or candidate_flags is None:
        return (
            np.zeros(query_frames, dtype=np.bool_),
            np.zeros((candidate_frames, batch), dtype=np.bool_),
        )
    qf, cf = np.asarray(query_flags, np.bool_), np.asarray(candidate_flags, np.bool_)
    if qf.shape != (query_frames,) or cf.shape != (candidate_frames, batch):
        raise ValueError(f"expected flags ({query_frames},) and ({candidate_frames}, {batch})")
    return np.ascontiguousarray(qf), np.ascontiguousarray(cf)


@cache
def band_cells(n: int, window: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """0-based (i, j) frame pairs with |i - j| <= window, in row-major visiting order."""

    if n < 1 or window < 0:
        raise ValueError(f"need n >= 1 and window >= 0, got n={n}, window={window}")
    rows, cols = [], []
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            rows.append(i - 1)
            cols.append(j - 1)
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)


def banded_dtw(cost: NDArray[np.float64], n: int, window: int) -> NDArray[np.float64]:
    """Normalised DTW score per candidate from band costs.

    ``cost`` has shape (cells, B): row c is the frame-pair cost at ``band_cells(n,
    window)[c]`` for each of B candidates. Returns (B,) scores ``C / n``, exactly as
    ``ball_dtw.dtw_from_cost_matrix`` would for each candidate.
    """

    rows, _ = band_cells(n, window)
    if cost.ndim != 2 or cost.shape[0] != len(rows):
        raise ValueError(f"expected cost shape ({len(rows)}, B), got {cost.shape}")
    # One contiguous row of band costs per candidate, so the kernel reads them in order.
    per_candidate = np.ascontiguousarray(cost.T, dtype=np.float64)
    return _banded_dtw_kernel(per_candidate, n, window)


def grouped_cost_dtw(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    terms: Sequence[CostTerm],
    window: int,
    query_flags: NDArray[np.bool_] | None = None,
    candidate_flags: NDArray[np.bool_] | None = None,
    flag_weight: float = 0.0,
    threads: int = 1,
) -> NDArray[np.float64]:
    """Normalised banded DTW of ``query`` (n, F) against each of B candidates.

    ``candidates`` has shape (n, F, B): candidate b's features are ``candidates[:, :, b]``
    (``np.stack(features, axis=-1)`` builds it). Frame costs come from ``terms`` (see
    ``CostTerm``). If flags are given (``query_flags`` (n,), ``candidate_flags`` (n, B)), a
    last term adds ``flag_weight`` to the cost where the two frames' flags differ, and
    ``flag_weight`` to the weight everywhere. Returns (B,) scores ``C / n``.

    ``threads > 1`` scores contiguous slices of the candidates on that many threads, each
    by the same kernel, so every score is identical; only the time changes.
    """

    if query.ndim != 2 or candidates.ndim != 3 or candidates.shape[:2] != query.shape:
        raise ValueError(
            f"expected query (n, F) and candidates (n, F, B), got {query.shape} and "
            f"{candidates.shape}"
        )
    if not terms:
        raise ValueError("need at least one cost term")
    n, features = query.shape
    batch = candidates.shape[2]
    band_cells(n, window)  # validates n and window
    check_term_columns(terms, features)
    qf, cf = flag_arrays(query_flags, candidate_flags, n, n, batch)

    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    arguments = (
        np.ascontiguousarray(query, dtype=np.float64),
        np.ascontiguousarray(candidates, dtype=np.float64),
        *cost_arrays(terms),
        qf,
        cf,
        float(flag_weight),
        query_flags is not None,
        window,
    )
    if threads == 1 or batch < 2:
        return _grouped_cost_dtw_kernel(*arguments)
    if threads > MAX_THREADS:
        raise ValueError(f"threads must be at most {MAX_THREADS} on this machine, got {threads}")
    numba.set_num_threads(threads)
    return _parallel_grouped_cost_dtw_kernel(*arguments, min(batch, threads))


@numba.njit(cache=True)
def _banded_dtw_kernel(cost: NDArray[np.float64], n: int, window: int) -> NDArray[np.float64]:
    """The DTW recursion for each candidate in turn; ``cost`` is (B, cells)."""

    batch = cost.shape[0]
    result = np.empty(batch)
    acc = np.full((n + 1, n + 1), np.inf)  # cells outside the band stay inf
    acc[0, 0] = 0.0
    for b in range(batch):
        has_nan = False
        c = 0
        for i in range(1, n + 1):
            for j in range(max(1, i - window), min(n, i + window) + 1):
                value = cost[b, c]
                c += 1
                if np.isnan(value):
                    has_nan = True
                acc[i, j] = value + min3(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
        result[b] = np.nan if has_nan else acc[n, n] / n
    return result


@numba.njit(cache=True)
def _grouped_cost_dtw_kernel(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    query_flags: NDArray[np.bool_],
    candidate_flags: NDArray[np.bool_],
    flag_weight: float,
    has_flags: bool,
    window: int,
) -> NDArray[np.float64]:
    """Frame costs (see ``CostTerm``) and the DTW recursion, for all candidates together.

    ``candidates`` is (n, F, B) and ``candidate_flags`` (n, B). ``prev`` and ``cur`` hold
    rows i - 1 and i of the DTW table, one column per candidate. Every inner loop runs over
    candidates, with the same operations per candidate as the per-pair code.
    """

    n, batch = candidates.shape[0], candidates.shape[2]
    prev = np.full((n + 1, batch), np.inf)
    cur = np.full((n + 1, batch), np.inf)
    prev[0, :] = 0.0
    total = np.empty(batch)
    weight = np.empty(batch)
    squares = np.empty(batch)
    has_nan = np.zeros(batch, dtype=np.bool_)
    for i in range(1, n + 1):
        cur[:, :] = np.inf
        for j in range(max(1, i - window), min(n, i + window) + 1):
            frame_costs(
                query[i - 1],
                candidates[j - 1],
                columns,
                starts,
                weights,
                kinds,
                total,
                weight,
                squares,
            )
            if has_flags:
                q_flag = query_flags[i - 1]
                flags = candidate_flags[j - 1]
                for b in range(batch):
                    total[b] += flag_weight * (1.0 if q_flag != flags[b] else 0.0)
                    weight[b] += flag_weight
            for b in range(batch):
                value = total[b] / weight[b]
                if value != value:
                    has_nan[b] = True
                cur[j, b] = value + min3(prev[j, b], cur[j - 1, b], prev[j - 1, b])
        prev, cur = cur, prev
    result: NDArray[np.float64] = prev[n] / n
    for b in range(batch):
        if has_nan[b]:
            result[b] = np.nan
    return result


@numba.njit(cache=True, parallel=True)
def _parallel_grouped_cost_dtw_kernel(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    query_flags: NDArray[np.bool_],
    candidate_flags: NDArray[np.bool_],
    flag_weight: float,
    has_flags: bool,
    window: int,
    chunks: int,
) -> NDArray[np.float64]:
    """``_grouped_cost_dtw_kernel`` on ``chunks`` contiguous slices of the candidates, in
    parallel. Each candidate is scored by the same code, so the result is identical."""

    batch = candidates.shape[2]
    result = np.empty(batch)
    size = (batch + chunks - 1) // chunks
    for c in numba.prange(chunks):
        begin = c * size
        end = min(batch, begin + size)
        if begin < end:
            result[begin:end] = _grouped_cost_dtw_kernel(
                query,
                candidates[:, :, begin:end],
                columns,
                starts,
                weights,
                kinds,
                query_flags,
                candidate_flags[:, begin:end],
                flag_weight,
                has_flags,
                window,
            )
    return result


@numba.njit(cache=True)
def frame_costs(
    query_frame: NDArray[np.float64],
    candidate_frames: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    total: NDArray[np.float64],
    weight: NDArray[np.float64],
    squares: NDArray[np.float64],
) -> None:
    """Weighted cost terms of one frame pair, for every candidate, into ``total``/``weight``.

    ``query_frame`` is (F,), ``candidate_frames`` (F, B); ``squares`` is scratch space.
    """

    total[:] = 0.0
    weight[:] = 0.0
    for g in range(weights.shape[0]):
        squares[:] = 0.0
        for t in range(starts[g], starts[g + 1]):
            q = query_frame[columns[t]]
            row = candidate_frames[columns[t]]
            for b in range(row.shape[0]):
                d = q - row[b]
                squares[b] += d * d
        w = weights[g]
        size = starts[g + 1] - starts[g]
        if kinds[g] == NORM:
            for b in range(squares.shape[0]):
                total[b] += w * np.sqrt(squares[b])
                weight[b] += w
        elif kinds[g] == RMS:
            for b in range(squares.shape[0]):
                total[b] += w * np.sqrt(squares[b] / size)
                weight[b] += w
        else:  # rms_if_defined: adding 0.0 leaves total and weight unchanged
            for b in range(squares.shape[0]):
                term = np.sqrt(squares[b] / size)
                defined = term == term
                total[b] += w * term if defined else 0.0
                weight[b] += w if defined else 0.0


@numba.njit(cache=True)
def min3(a: float, b: float, c: float) -> float:
    """min(a, b, c) for non-NaN values (NaN costs are handled by the callers)."""

    m = min(a, b)
    return min(m, c)


def in_chunks[T](
    score: Callable[[Sequence[T]], NDArray[np.float64]],
    candidates: Sequence[T],
    size: int = CANDIDATE_CHUNK,
) -> NDArray[np.float64]:
    """``score(candidates)`` computed ``size`` candidates at a time and concatenated."""

    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    if len(candidates) <= size:
        return score(candidates)
    return np.concatenate(
        [score(candidates[i : i + size]) for i in range(0, len(candidates), size)]
    )
