"""Lower bounds on the banded DTW distances, for pruning nearest-neighbour search.

``grouped_cost_lower_bounds(query, candidates, terms, window)`` returns, for each
candidate, a value that is never larger than ``grouped_cost_dtw`` with the same
arguments. A retriever can then skip a candidate whose bound already exceeds the k-th
best distance found so far, without changing the result (see
``nearest_neighbor_retrieval_algorithms.cascade``).

The bound (LB_Keogh, generalised to weighted groups of features)
------------------------------------------------------------------
For candidate frame j, DTW only pairs it with query frames i in the band
``|i - j| <= window``. Over those frames the query's feature f lies between

    lower[j, f] = min(query[i, f]) and upper[j, f] = max(query[i, f]),

so for every such i, ``|query[i, f] - c[j, f]| >= gap[j, f]``, the distance from
``c[j, f]`` to ``[lower, upper]`` (0 inside it). Each cost term (RMS or Euclidean over
its columns) grows with every column's difference, so evaluating it on the gaps gives a
value no larger than the term at any (i, j) in the band; with fixed weights the same
holds for the weighted mean, the frame cost. Every warping path visits each candidate
frame at least once and frame costs are non-negative, so

    DTW(query, c) / n >= sum_j frame_bound(j) / n.

Floating point: the per-frame bound is computed with the same operations, in the same
order, as the frame cost, on values that are never larger, and rounding is monotone, so
``frame_bound(j) <= cost(i, j)`` holds exactly. Only the final sums differ in length and
order, so the result is scaled down by ``SAFETY_FACTOR`` (1 - 1e-9), far more than the
rounding of a few hundred additions (about 1e-14 relative).

Only ``"rms"`` and ``"norm"`` terms are supported. An ``"rms_if_defined"`` term changes
the weights frame by frame, so the weighted mean is no longer monotone in the gaps; such
frame costs (the interaction distance's) are bounded by ``weighted_mean_bounds`` instead.

A candidate whose features contain NaN gets a bound of -inf, so a retriever always
scores it exactly (and sees the same result or error as brute force).
"""

from __future__ import annotations

from collections.abc import Sequence

import numba
import numpy as np
from numpy.typing import NDArray

from .banded_dtw import CostTerm, band_cells

SAFETY_FACTOR = 1.0 - 1e-9
# numba's thread count before anything lowers it: the core count, or NUMBA_NUM_THREADS.
_MAX_THREADS = numba.get_num_threads()
_CHUNKS_PER_THREAD = 4  # ranges per thread, so a slow thread does not hold up the rest
_BOUNDED_KINDS = {"rms": 0, "norm": 1}


def query_envelope(
    query: NDArray[np.float64], window: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per frame j, the min and max of each query feature over frames ``|i - j| <= window``."""

    if query.ndim != 2 or len(query) == 0:
        raise ValueError(f"expected query (n, F) with n >= 1, got {query.shape}")
    band_cells(len(query), window)  # validates window
    n = len(query)
    lower, upper = np.empty_like(query), np.empty_like(query)
    for j in range(n):
        frames = query[max(0, j - window) : min(n, j + window + 1)]
        lower[j], upper[j] = frames.min(axis=0), frames.max(axis=0)
    return lower, upper


def grouped_cost_lower_bounds(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    terms: Sequence[CostTerm],
    window: int,
    envelope: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    threads: int = 1,
) -> NDArray[np.float64]:
    """(B,) lower bounds on ``grouped_cost_dtw(query, candidates, terms, window)``.

    Same shapes as ``grouped_cost_dtw``: ``query`` (n, F), ``candidates`` (n, F, B).
    ``envelope`` is ``query_envelope(query, window)``, if already computed (it depends
    only on the query, so batches of candidates can share it).

    ``threads > 1`` splits the candidates into contiguous chunks bounded on that many
    threads. Each candidate's bound is computed by the same operations in the same order
    either way, so the result is identical; only the time changes. Keep the default when
    the caller already runs in parallel processes (``stratalign evaluate`` does).
    """

    check_threads(threads)

    if query.ndim != 2 or candidates.ndim != 3 or candidates.shape[:2] != query.shape:
        raise ValueError(
            f"expected query (n, F) and candidates (n, F, B), got {query.shape} and "
            f"{candidates.shape}"
        )
    if not terms:
        raise ValueError("need at least one cost term")
    unsupported = [t.kind for t in terms if t.kind not in _BOUNDED_KINDS]
    if unsupported:
        raise ValueError(f"no lower bound for cost term kinds {unsupported}")
    features = query.shape[1]
    columns = [c for term in terms for c in term.columns]
    if min(columns) < 0 or max(columns) >= features:
        raise ValueError(f"cost term columns must lie in [0, {features}), got {columns}")
    if envelope is None:
        envelope = query_envelope(np.asarray(query, dtype=np.float64), window)
    lower, upper = envelope
    if lower.shape != query.shape or upper.shape != query.shape:
        raise ValueError(f"envelope must have the query's shape {query.shape}")
    arguments = (
        lower,
        upper,
        np.ascontiguousarray(candidates, dtype=np.float64),
        np.array(columns, dtype=np.int64),
        np.cumsum([0] + [len(term.columns) for term in terms], dtype=np.int64),
        np.array([float(term.weight) for term in terms], dtype=np.float64),
        np.array([_BOUNDED_KINDS[term.kind] for term in terms], dtype=np.int64),
    )
    if threads == 1:
        bounds = _lower_bounds_kernel(*arguments)
    else:
        numba.set_num_threads(threads)
        bounds = _parallel_lower_bounds_kernel(*arguments, threads * _CHUNKS_PER_THREAD)
    result: NDArray[np.float64] = bounds * SAFETY_FACTOR
    return result


def max_threads() -> int:
    """The most threads the compiled kernels can use on this machine."""

    return _MAX_THREADS


def check_threads(threads: int) -> None:
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    if threads > max_threads():
        raise ValueError(f"threads must be at most {max_threads()} on this machine, got {threads}")


@numba.njit(cache=True)
def _lower_bounds_kernel(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    candidates: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
) -> NDArray[np.float64]:
    """sum_j frame_bound(j) / n per candidate; candidates (n, F, B), envelopes (n, F)."""

    result = np.empty(candidates.shape[2])
    _bound_range(lower, upper, candidates, columns, starts, weights, kinds, 0, len(result), result)
    return result


@numba.njit(cache=True, parallel=True)
def _parallel_lower_bounds_kernel(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    candidates: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    chunks: int,
) -> NDArray[np.float64]:
    """``_lower_bounds_kernel`` with the candidates split into ``chunks`` contiguous ranges,
    bounded in parallel (each range by the same code, so the values are identical)."""

    batch = candidates.shape[2]
    result = np.empty(batch)
    size = (batch + chunks - 1) // chunks
    for c in numba.prange(chunks):
        begin = c * size
        end = min(batch, begin + size)
        if begin < end:
            _bound_range(
                lower, upper, candidates, columns, starts, weights, kinds, begin, end, result
            )
    return result


@numba.njit(cache=True)
def _bound_range(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    candidates: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    begin: int,
    end: int,
    result: NDArray[np.float64],
) -> None:
    """Write the bounds of candidates [begin, end) into ``result[begin:end]``.

    The inner loops are branch-free so they vectorise across candidates: the gap is
    ``max(v - hi, lo - v, 0)`` (equal to the case analysis in the module docstring) and
    ``nans`` accumulates ``v - v``, which is 0 unless v is NaN.
    """

    n = candidates.shape[0]
    width = end - begin
    sums = np.zeros(width)
    total = np.empty(width)
    squares = np.empty(width)
    nans = np.zeros(width)
    for j in range(n):
        total[:] = 0.0
        weight = 0.0
        for g in range(weights.shape[0]):
            squares[:] = 0.0
            for t in range(starts[g], starts[g + 1]):
                lo = lower[j, columns[t]]
                hi = upper[j, columns[t]]
                row = candidates[j, columns[t], begin:end]
                for b in range(width):
                    v = row[b]
                    above = v - hi
                    below = lo - v
                    gap = max(above, below, 0.0)  # NaN is caught by nans below
                    squares[b] += gap * gap
                    nans[b] += v - v
            w = weights[g]
            size = starts[g + 1] - starts[g]
            if kinds[g] == 1:  # norm
                for b in range(width):
                    total[b] += w * np.sqrt(squares[b])
            else:  # rms
                for b in range(width):
                    total[b] += w * np.sqrt(squares[b] / size)
            weight += w
        for b in range(width):
            sums[b] += total[b] / weight
    for b in range(width):
        result[begin + b] = -np.inf if nans[b] != 0.0 else sums[b] / n  # NaN != 0
