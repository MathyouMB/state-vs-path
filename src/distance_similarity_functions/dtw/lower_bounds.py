"""Lower bounds on the banded DTW distances, for pruning nearest-neighbour search.

``grouped_cost_lower_bounds(query, candidates, terms, window)`` returns, for each candidate, a
value never larger than ``grouped_cost_dtw`` with the same arguments (LB_Keogh, generalised to
weighted groups of features). Only ``"rms"`` and ``"norm"`` terms are supported; frame costs with
``"rms_if_defined"`` terms are bounded by ``weighted_mean_bounds``. A candidate with NaN gets -inf.

The proof, and why it also holds in floating point: ``docs/methods/lower_bounds.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import numba
import numpy as np
from numpy.typing import NDArray

from .banded import KIND_CODES, NORM, CostTerm, TermKind, band_cells
from .threads import CHUNKS_PER_THREAD, check_threads

SAFETY_FACTOR = 1.0 - 1e-9
PARALLEL_BOXES = 256  # boxes per box_lower_bounds call before it uses several threads
_BOUNDED_KINDS: dict[TermKind, int] = {kind: KIND_CODES[kind] for kind in ("rms", "norm")}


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
        bounds = _parallel_lower_bounds_kernel(*arguments, threads * CHUNKS_PER_THREAD)
    result: NDArray[np.float64] = bounds * SAFETY_FACTOR
    return result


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
    ``max(v - hi, lo - v, 0)`` (the gap to [lower, upper] in docs/methods/lower_bounds.md) and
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
            if kinds[g] == NORM:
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


def box_lower_bounds(
    envelopes: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    box_lower: NDArray[np.float64],
    box_upper: NDArray[np.float64],
    terms: Sequence[CostTerm],
    blocks: NDArray[np.int64],
    sizes: NDArray[np.int64],
    threads: int = 1,
) -> NDArray[np.float64]:
    """Lower bounds on ``grouped_cost_dtw`` from a query to anything inside each box.

    A box is the per-frame, per-feature min (``box_lower``) and max (``box_upper``) of a set of
    candidates. Boxes are stored in blocks, (P, n, F, W): block p holds W boxes, each laid out
    as candidates are, so one block is contiguous in memory. A box's bound is at most
    ``grouped_cost_lower_bounds`` of every candidate inside it, and equals it when
    ``box_lower`` and ``box_upper`` are both that candidate's features.

    ``envelopes`` are ``query_envelope(version, window)`` of one or more versions of the query
    (a query and its mirror image); each box gets the smallest of their bounds. The result
    is the bounds of the first ``sizes[r]`` boxes of each block ``blocks[r]``, one block after
    another. Calls with fewer than ``PARALLEL_BOXES`` boxes run on one thread whatever
    ``threads`` is, since starting the threads would take longer; the values are the same.
    """

    check_threads(threads)
    if not envelopes:
        raise ValueError("need at least one envelope")
    lowers = np.stack([lower for lower, _ in envelopes])
    uppers = np.stack([upper for _, upper in envelopes])
    if box_lower.shape != box_upper.shape or box_lower.shape[1:3] != lowers.shape[1:]:
        raise ValueError(
            f"expected boxes (P, n, F, W) with (n, F) = {lowers.shape[1:]}, got "
            f"{box_lower.shape} and {box_upper.shape}"
        )
    if blocks.shape != sizes.shape or blocks.ndim != 1:
        raise ValueError(f"expected blocks and sizes of one shape (R,), got {blocks.shape}")
    if len(sizes) and (sizes.min() < 0 or sizes.max() > box_lower.shape[3]):
        raise ValueError(f"block sizes must lie in [0, {box_lower.shape[3]}]")
    columns, starts, weights, kinds = _term_arrays(tuple(terms))
    offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    result = np.empty(int(offsets[-1]))
    arguments = (
        lowers,
        uppers,
        box_lower,
        box_upper,
        columns,
        starts,
        weights,
        kinds,
        np.ascontiguousarray(blocks, dtype=np.int64),
        offsets,
        result,
    )
    if threads == 1 or len(result) < PARALLEL_BOXES:
        _box_bounds_kernel(*arguments)
    else:
        numba.set_num_threads(threads)
        _parallel_box_bounds_kernel(*arguments)
    bounds: NDArray[np.float64] = result * SAFETY_FACTOR
    return bounds


def blocked(array: NDArray[np.float64], width: int) -> NDArray[np.float64]:
    """(n, F, B) values as (ceil(B / width), n, F, width) blocks of ``width`` consecutive
    ones, for ``box_lower_bounds``; the last block is padded with zeros."""

    n, features, count = array.shape
    blocks = -(-count // width)
    out = np.zeros((blocks, n, features, width))
    full = count // width
    if full:
        out[:full] = (
            array[:, :, : full * width].reshape(n, features, full, width).transpose(2, 0, 1, 3)
        )
    if full < blocks:
        out[full, :, :, : count - full * width] = array[:, :, full * width :]
    return out


@cache
def _term_arrays(
    terms: tuple[CostTerm, ...],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """The kernels' columns, group starts, weights and kind codes for ``terms``."""

    unsupported = [t.kind for t in terms if t.kind not in _BOUNDED_KINDS]
    if not terms or unsupported:
        raise ValueError(f"need rms or norm cost terms, got {[t.kind for t in terms]}")
    return (
        np.array([c for term in terms for c in term.columns], dtype=np.int64),
        np.cumsum([0] + [len(term.columns) for term in terms], dtype=np.int64),
        np.array([float(term.weight) for term in terms], dtype=np.float64),
        np.array([_BOUNDED_KINDS[term.kind] for term in terms], dtype=np.int64),
    )


@numba.njit(cache=True)
def _box_bounds_kernel(
    lowers: NDArray[np.float64],
    uppers: NDArray[np.float64],
    box_lower: NDArray[np.float64],
    box_upper: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    blocks: NDArray[np.int64],
    offsets: NDArray[np.int64],
    result: NDArray[np.float64],
) -> None:
    """Each block's box bounds into ``result[offsets[r]:offsets[r + 1]]``, one at a time."""

    for r in range(len(blocks)):
        _box_range(
            lowers,
            uppers,
            box_lower[blocks[r]],
            box_upper[blocks[r]],
            columns,
            starts,
            weights,
            kinds,
            0,
            offsets[r + 1] - offsets[r],
            offsets[r],
            result,
        )


@numba.njit(cache=True, parallel=True)
def _parallel_box_bounds_kernel(
    lowers: NDArray[np.float64],
    uppers: NDArray[np.float64],
    box_lower: NDArray[np.float64],
    box_upper: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    blocks: NDArray[np.int64],
    offsets: NDArray[np.int64],
    result: NDArray[np.float64],
) -> None:
    """``_box_bounds_kernel`` with the blocks bounded in parallel (the same values)."""

    for r in numba.prange(len(blocks)):
        _box_range(
            lowers,
            uppers,
            box_lower[blocks[r]],
            box_upper[blocks[r]],
            columns,
            starts,
            weights,
            kinds,
            0,
            offsets[r + 1] - offsets[r],
            offsets[r],
            result,
        )


@numba.njit(cache=True)
def _box_range(
    lowers: NDArray[np.float64],
    uppers: NDArray[np.float64],
    box_lower: NDArray[np.float64],
    box_upper: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    begin: int,
    end: int,
    out: int,
    result: NDArray[np.float64],
) -> None:
    """Bounds of boxes [begin, end) into ``result[out:out + end - begin]``.

    For each envelope, the same operations in the same order as ``_bound_range``, with the
    gap from the box ``[box_lower, box_upper]`` to the envelope ``[lower, upper]`` in place of
    the gap from one value: ``max(box_lower - upper, lower - box_upper, 0)``. The smallest
    bound over the envelopes is kept.
    """

    width = end - begin
    sums = np.empty(width)
    nans = np.zeros(width)
    for b in range(width):
        result[out + b] = np.inf
    for v in range(lowers.shape[0]):
        _box_sums(
            lowers[v],
            uppers[v],
            box_lower,
            box_upper,
            columns,
            starts,
            weights,
            kinds,
            begin,
            end,
            sums,
            nans,
        )
        for b in range(width):
            result[out + b] = min(result[out + b], sums[b] / box_lower.shape[0])
    for b in range(width):
        if nans[b] != 0.0:  # NaN != 0
            result[out + b] = -np.inf


@numba.njit(cache=True)
def _box_sums(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    box_lower: NDArray[np.float64],
    box_upper: NDArray[np.float64],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    begin: int,
    end: int,
    sums: NDArray[np.float64],
    nans: NDArray[np.float64],
) -> None:
    """``sum_j frame_bound(j)`` of boxes [begin, end) against one envelope into ``sums``;
    ``nans`` accumulates ``v - v`` of every box value, which is 0 unless one is NaN."""

    width = end - begin
    total = np.empty(width)
    squares = np.empty(width)
    sums[:] = 0.0
    for j in range(box_lower.shape[0]):
        total[:] = 0.0
        weight = 0.0
        for g in range(weights.shape[0]):
            squares[:] = 0.0
            for t in range(starts[g], starts[g + 1]):
                lo = lower[j, columns[t]]
                hi = upper[j, columns[t]]
                row_lower = box_lower[j, columns[t], begin:end]
                row_upper = box_upper[j, columns[t], begin:end]
                for b in range(width):
                    low = row_lower[b]
                    high = row_upper[b]
                    above = low - hi
                    below = lo - high
                    gap = max(above, below, 0.0)  # NaN is caught by nans
                    squares[b] += gap * gap
                    nans[b] += (low - low) + (high - high)
            w = weights[g]
            size = starts[g + 1] - starts[g]
            if kinds[g] == NORM:
                for b in range(width):
                    total[b] += w * np.sqrt(squares[b])
            else:  # rms
                for b in range(width):
                    total[b] += w * np.sqrt(squares[b] / size)
            weight += w
        for b in range(width):
            sums[b] += total[b] / weight
