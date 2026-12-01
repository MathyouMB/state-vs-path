"""Banded DTW tables that grow with the query: a frame more of both sequences at a time.

The live search compares the first m frames of a possession with the first m frames of
every stored situation (``FeatureIndex.prefix``). When the possession gains a frame, both
sequences gain one, and the DTW table of the shorter pair is the top-left corner of the
longer pair's table, since a cell depends only on the cells above and to the left of it.
A candidate's table is therefore extended rather than filled again, and only its last row
and column (``TableEdges``) are needed for that: ``2 * window + 1`` cells per candidate.

- ``empty_edges(count, window)``: the edges of ``count`` tables of no frames.
- ``grow_tables(query, candidates, edges, terms, window, ...)``: extends the tables to the
  query's length, in place, and returns each candidate's normalised distance at that length.

Exactness: every cell is computed by the same operations on the same values as in
``banded.grouped_cost_dtw`` (the same frame cost, ``banded.frame_costs``, and the same
recursion), so a grown table's distance equals ``grouped_cost_dtw`` on the two prefixes
exactly. Why the extension is the whole table: ``docs/methods/growing_search.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from .banded import KIND_CODES, CostTerm, band_cells, frame_costs, min3
from .threads import check_threads

CORNER = 0  # the row of ``TableEdges.cells`` holding each table's last cell


@dataclass
class TableEdges:
    """The last row and column of each candidate's DTW table at ``frames`` frames.

    ``cells`` is (2 * window + 1, B): row ``CORNER`` holds the last cell, row d (1 <= d <=
    window) the cell d frames to its left in the last row, and row ``window + d`` the cell
    d frames above it in the last column, inf where the table has no such cell. ``has_nan``
    is (B,): whether a frame cost so far was NaN, which makes the distance NaN.
    """

    cells: NDArray[np.float64]
    has_nan: NDArray[np.bool_]
    frames: int

    @property
    def window(self) -> int:
        return int(self.cells.shape[0] - 1) // 2

    def __len__(self) -> int:
        return int(self.cells.shape[1])

    def take(self, kept: NDArray[np.int64]) -> TableEdges:
        """The edges of the tables ``kept``, in that order."""

        return TableEdges(self.cells[:, kept], self.has_nan[kept], self.frames)

    def joined(self, other: TableEdges) -> TableEdges:
        """These tables followed by ``other``'s, both of the same length and window."""

        if other.frames != self.frames or other.cells.shape[0] != self.cells.shape[0]:
            raise ValueError("can only join tables of the same length and window")
        return TableEdges(
            np.concatenate([self.cells, other.cells], axis=1),
            np.concatenate([self.has_nan, other.has_nan]),
            self.frames,
        )


def empty_edges(count: int, window: int) -> TableEdges:
    """The edges of ``count`` tables of no frames: only the origin cell, 0, exists."""

    band_cells(1, window)  # validates window
    cells = np.full((2 * window + 1, count), np.inf)
    cells[CORNER] = 0.0
    return TableEdges(cells, np.zeros(count, dtype=np.bool_), 0)


def grow_tables(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    edges: TableEdges,
    terms: Sequence[CostTerm],
    window: int,
    query_flags: NDArray[np.bool_] | None = None,
    candidate_flags: NDArray[np.bool_] | None = None,
    flag_weight: float = 0.0,
    threads: int = 1,
) -> NDArray[np.float64]:
    """Grow each candidate's table from ``edges.frames`` frames to the query's n, in place,
    and return the (B,) normalised distances ``C / n`` at n frames.

    ``query`` is the query's first n frames (n, F). ``candidates`` (L, F, B) are the
    candidates' frames ``n - L`` to n - 1, which must include every frame from
    ``edges.frames - window`` on (the earlier ones are not read). Frame costs come from
    ``terms`` and the flags as in ``banded.grouped_cost_dtw``; ``candidate_flags`` are (L, B),
    for the same frames as ``candidates``. Each distance equals ``grouped_cost_dtw`` of the
    query and that candidate's first n frames, exactly.

    ``threads > 1`` grows contiguous slices of the tables on that many threads, each by the
    same code, so the result is identical.
    """

    if query.ndim != 2 or candidates.ndim != 3 or candidates.shape[1] != query.shape[1]:
        raise ValueError(
            f"expected query (n, F) and candidates (L, F, B), got {query.shape} and "
            f"{candidates.shape}"
        )
    n, features = query.shape
    frames, _, batch = candidates.shape
    if len(edges) != batch or edges.window != window:
        raise ValueError(f"expected edges of {batch} tables with window {window}")
    if n <= edges.frames:
        raise ValueError(f"the query must be longer than the tables' {edges.frames} frames")
    offset = n - frames
    if not 0 <= offset <= max(0, edges.frames - window):
        raise ValueError(
            f"candidates must hold frames {max(0, edges.frames - window)} to {n - 1}, "
            f"got {offset} to {n - 1}"
        )
    if not terms:
        raise ValueError("need at least one cost term")
    columns = [c for term in terms for c in term.columns]
    if min(columns) < 0 or max(columns) >= features:
        raise ValueError(f"cost term columns must lie in [0, {features}), got {columns}")
    qf, cf = _flag_arrays(query_flags, candidate_flags, n, frames, batch)
    check_threads(threads)

    cost_terms = (
        np.array(columns, dtype=np.int64),
        np.cumsum([0] + [len(term.columns) for term in terms], dtype=np.int64),
        np.array([float(term.weight) for term in terms], dtype=np.float64),
        np.array([KIND_CODES[term.kind] for term in terms], dtype=np.int64),
    )
    arguments = (
        np.ascontiguousarray(query, dtype=np.float64),
        np.ascontiguousarray(candidates, dtype=np.float64),
        offset,
        edges.cells,
        edges.has_nan,
        edges.frames,
        n,
        cost_terms,
        qf,
        cf,
        float(flag_weight),
        query_flags is not None,
        window,
    )
    if threads == 1 or batch < 2:
        _grow_kernel(*arguments)
    else:
        numba.set_num_threads(threads)
        _parallel_grow_kernel(*arguments, min(batch, threads))
    edges.frames = n
    distances: NDArray[np.float64] = np.where(edges.has_nan, np.nan, edges.cells[CORNER] / n)
    return distances


def _flag_arrays(
    query_flags: NDArray[np.bool_] | None,
    candidate_flags: NDArray[np.bool_] | None,
    n: int,
    frames: int,
    batch: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The flags as the kernel takes them: the given ones, checked, or all False."""

    if (query_flags is None) != (candidate_flags is None):
        raise ValueError("give both query_flags and candidate_flags, or neither")
    if query_flags is None or candidate_flags is None:
        return np.zeros(n, dtype=np.bool_), np.zeros((frames, batch), dtype=np.bool_)
    qf, cf = np.asarray(query_flags, np.bool_), np.asarray(candidate_flags, np.bool_)
    if qf.shape != (n,) or cf.shape != (frames, batch):
        raise ValueError(f"expected flags ({n},) and ({frames}, {batch})")
    return np.ascontiguousarray(qf), np.ascontiguousarray(cf)


CostArrays = tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]


@numba.njit(cache=True)
def _grow_kernel(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    offset: int,
    cells: NDArray[np.float64],
    has_nan: NDArray[np.bool_],
    start: int,
    stop: int,
    cost_terms: CostArrays,
    query_flags: NDArray[np.bool_],
    candidate_flags: NDArray[np.bool_],
    flag_weight: float,
    has_flags: bool,
    window: int,
) -> None:
    """Grow the tables one frame at a time from ``start`` frames to ``stop``.

    Going from m frames to m + 1 adds the cells (m + 1, j) and (j, m + 1) for j from
    m + 1 - window to m, and the corner (m + 1, m + 1), with 1-based frames as in
    ``banded``; ``row[d]`` and ``column[d]`` are the new cells d frames from the corner.
    Every cell is ``frame cost + min3(up, left, diagonal)``, as in ``grouped_cost_dtw``.
    """

    batch = cells.shape[1]
    scratch = (np.empty(batch), np.empty(batch), np.empty(batch))
    value = np.empty(batch)
    row = np.full((window + 2, batch), np.inf)  # row[window + 1] is outside the band
    column = np.full((window + 2, batch), np.inf)
    flags = (query_flags, candidate_flags, flag_weight, has_flags)
    for m in range(start, stop):
        last = m + 1
        for d in range(window, 0, -1):  # the new row, left to right
            j = last - d
            if j < 1:
                row[d, :] = np.inf
                continue
            _costs(query, candidates, offset, last, j, cost_terms, flags, scratch, value, has_nan)
            for b in range(batch):
                up = cells[CORNER, b] if d == 1 else cells[d - 1, b]  # (m, j)
                row[d, b] = value[b] + min3(up, row[d + 1, b], cells[d, b])
        for d in range(window, 0, -1):  # the new column, top to bottom
            i = last - d
            if i < 1:
                column[d, :] = np.inf
                continue
            _costs(query, candidates, offset, i, last, cost_terms, flags, scratch, value, has_nan)
            for b in range(batch):
                left = cells[CORNER, b] if d == 1 else cells[window + d - 1, b]  # (i, m)
                column[d, b] = value[b] + min3(column[d + 1, b], left, cells[window + d, b])
        _costs(query, candidates, offset, last, last, cost_terms, flags, scratch, value, has_nan)
        for b in range(batch):
            cells[CORNER, b] = value[b] + min3(column[1, b], row[1, b], cells[CORNER, b])
            for d in range(1, window + 1):
                cells[d, b] = row[d, b]
                cells[window + d, b] = column[d, b]


@numba.njit(cache=True)
def _costs(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    offset: int,
    i: int,
    j: int,
    cost_terms: CostArrays,
    flags: tuple[NDArray[np.bool_], NDArray[np.bool_], float, bool],
    scratch: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    value: NDArray[np.float64],
    has_nan: NDArray[np.bool_],
) -> None:
    """The frame cost of query frame i and candidate frame j (1-based) for every candidate,
    into ``value``, as ``grouped_cost_dtw`` computes it; a NaN marks ``has_nan``."""

    columns, starts, weights, kinds = cost_terms
    query_flags, candidate_flags, flag_weight, has_flags = flags
    total, weight, squares = scratch
    frames = candidates[j - 1 - offset]
    frame_costs(query[i - 1], frames, columns, starts, weights, kinds, total, weight, squares)
    if has_flags:
        q_flag = query_flags[i - 1]
        candidate_frame_flags = candidate_flags[j - 1 - offset]
        for b in range(total.shape[0]):
            total[b] += flag_weight * (1.0 if q_flag != candidate_frame_flags[b] else 0.0)
            weight[b] += flag_weight
    for b in range(total.shape[0]):
        value[b] = total[b] / weight[b]
        if value[b] != value[b]:
            has_nan[b] = True


@numba.njit(cache=True, parallel=True)
def _parallel_grow_kernel(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    offset: int,
    cells: NDArray[np.float64],
    has_nan: NDArray[np.bool_],
    start: int,
    stop: int,
    cost_terms: CostArrays,
    query_flags: NDArray[np.bool_],
    candidate_flags: NDArray[np.bool_],
    flag_weight: float,
    has_flags: bool,
    window: int,
    chunks: int,
) -> None:
    """``_grow_kernel`` on ``chunks`` contiguous slices of the tables, in parallel. Each
    table is grown by the same code, so the result is identical."""

    batch = cells.shape[1]
    size = (batch + chunks - 1) // chunks
    for c in numba.prange(chunks):
        begin = c * size
        end = min(batch, begin + size)
        if begin < end:
            _grow_kernel(
                query,
                candidates[:, :, begin:end],
                offset,
                cells[:, begin:end],
                has_nan[begin:end],
                start,
                stop,
                cost_terms,
                query_flags,
                candidate_flags[:, begin:end],
                flag_weight,
                has_flags,
                window,
            )
