"""Exact k-NN for a query that grows a frame at a time: the possession in progress.

``GrowingSearch(index, k, exclude_match).search(query)`` returns, for a query of m frames,
exactly what ``index.prefix(m).search(query, k, exclude_match)`` returns. When the next
query is the same possession one or more frames longer, it updates its answer instead of
searching again: the research program's "incremental maintenance of the result set as the
live prefix grows" (Project 4, problem statement (iv)).

- Every stored situation keeps the final part of its lower bound (``FeatureIndex``'s): the
  terms of its frames whose band of query frames has all arrived. Each new query frame
  completes one more frame of every situation, so this part only grows, by one term per
  frame. The situations it does not rule out also get the terms of their last ``window``
  frames, which a longer query would change.
- The situations scored so far keep the last row and column of their DTW table
  (``distance_similarity_functions.dtw.growing``), so a new frame costs each of them
  ``2 * window + 1`` cells, not a new table.
- A table whose smallest edge cell (its floor, a bound at every later length) puts it out
  of reach is set aside rather than grown. It comes back, catching up on the frames it
  missed, once its bounds are within reach again.

A query that does not continue the last one (another possession, or a shorter query)
starts a new search. Why the answer is exact, and what it costs:
``docs/methods/growing_search.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.dtw.growing import TableEdges, empty_edges, grow_tables
from distance_similarity_functions.dtw.lower_bounds import (
    grouped_cost_lower_bounds,
    query_envelope,
)
from distance_similarity_functions.dtw.threads import CHUNKS_PER_THREAD
from distance_similarity_functions.dtw.weighted_mean_bounds import (
    VariableWeightEnvelope,
    variable_weight_envelope,
    variable_weight_lower_bounds,
)
from distance_similarity_functions.mirror import nearer
from soccer_situation_domain.situation import Situation, situation_key

from .base import check_k
from .feature_index import (
    FIRST_SCORED_PER_NEIGHBOUR,
    FeatureIndex,
    IndexHit,
    IndexSearchStats,
    gather_rows,
    kth_distance,
)

# The rest of the bound is computed for just the situations that need it when they are at
# most this fraction of the index (their frames are gathered), otherwise for every one.
GATHERED_AT_MOST = 1 / 16
PARALLEL_AT_LEAST = 1024  # situations in a kernel call before it runs on several threads


@dataclass(frozen=True)
class GrowingSearchStats(IndexSearchStats):
    """One update's ``IndexSearchStats``. Its ``scored`` are the tables grown (resumed ones
    included) and started, and ``second_stage`` the situations given the rest of their
    bound."""

    grown: int = 0  # tables grown by the new frames, resumed ones included
    started: int = 0  # tables started from the first frame
    resumed: int = 0  # tables set aside earlier that caught up and came back


class SetAsideTables:
    """Tables not grown for now: each one's row, its edges per query version at the length
    it stopped at, that length, and its floor (its smallest edge cell over the versions)."""

    def __init__(self, versions: int, window: int) -> None:
        self.rows = np.empty(0, dtype=np.int64)
        self.cells = np.empty((versions, 2 * window + 1, 0))
        self.lengths = np.empty(0, dtype=np.int64)
        self.floors = np.empty(0)

    def __len__(self) -> int:
        return len(self.rows)

    def add(
        self, rows: NDArray[np.int64], tables: list[TableEdges], floors: NDArray[np.float64]
    ) -> None:
        """Set aside ``rows``' tables, all as long as ``tables``."""

        self.rows = np.concatenate([self.rows, rows])
        self.cells = np.concatenate([self.cells, np.stack([t.cells for t in tables])], axis=2)
        self.lengths = np.concatenate([self.lengths, np.full(len(rows), tables[0].frames)])
        self.floors = np.concatenate([self.floors, floors])

    def take_back(
        self, back: NDArray[np.bool_]
    ) -> list[tuple[NDArray[np.int64], list[TableEdges]]]:
        """Remove the tables ``back`` and return them, by length: rows and one
        ``TableEdges`` per version. A set-aside table never has a NaN cost (it would have
        raised when scored)."""

        groups = []
        for length in np.unique(self.lengths[back]):
            positions = np.flatnonzero(back & (self.lengths == length))
            no_nan = np.zeros(len(positions), dtype=np.bool_)
            tables = [
                TableEdges(version[:, positions], no_nan.copy(), int(length))
                for version in self.cells
            ]
            groups.append((self.rows[positions], tables))
        kept = np.flatnonzero(~back)
        self.rows, self.lengths, self.floors = (
            self.rows[kept],
            self.lengths[kept],
            self.floors[kept],
        )
        self.cells = self.cells[:, :, kept]
        return groups


class GrowingSearch:
    """The k nearest stored situations to a query that grows, kept up to date."""

    # The state of the current query, set by ``_begin`` and updated by each search.
    _frames: int  # the last query's length
    _versions: list[NDArray[np.float64]]  # its features, and its mirror image's
    _flags: NDArray[np.bool_] | None
    _hits: list[IndexHit]
    _own: int | None  # its row in the index, if it is stored
    _closed: NDArray[np.bool_]  # (N,) never opened: excluded, or already scored
    _candidates: int  # stored situations it is searched against
    _complete_terms: NDArray[np.float64]  # (V, N) the bound terms of the complete frames
    _completed_frames: int
    _envelopes: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    _variable_envelopes: list[VariableWeightEnvelope]
    _rows: NDArray[np.int64]  # the situations whose tables are grown, with
    _distances: NDArray[np.float64]  # their distances and
    _tables: list[TableEdges]  # their DTW tables, one TableEdges per version
    _set_aside: SetAsideTables  # tables not grown for now

    def __init__(self, index: FeatureIndex, k: int, exclude_match: str | None = None) -> None:
        check_k(k)
        self.index = index
        self.k = k
        self.exclude_match = exclude_match
        self._outside = index.outside_match(exclude_match)
        self._version_count = 2 if index.distance.mirror_columns else 1  # with the mirror image
        self._begin(None)

    @property
    def frames(self) -> int:
        """How long the last query was (0 before the first)."""

        return self._frames

    @property
    def tables(self) -> int:
        """How many situations have a DTW table: every one scored since the search began."""

        return len(self._rows) + self.set_aside

    @property
    def set_aside(self) -> int:
        """How many of those tables are set aside, not grown for now."""

        return len(self._set_aside)

    def search(self, query: Situation) -> list[IndexHit]:
        return self.search_with_stats(query)[0]

    def search_with_stats(self, query: Situation) -> tuple[list[IndexHit], GrowingSearchStats]:
        """The k nearest stored situations to ``query``, nearest first, as
        ``index.prefix(len(query)).search`` finds them: updated if ``query`` continues the
        last query, searched afresh if not."""

        start = time.perf_counter()
        frames = len(query.tracking.timestamps)
        versions, flags = self.index.prefix(frames).query_features(query)
        own = self.index.row_of(situation_key(query))
        continues = self._starts_with_last(versions, flags, own)
        if continues and frames == self._frames:
            return self._hits, GrowingSearchStats(self._candidates, 0, 0.0, 0.0, bounded=0)
        if not continues:
            self._begin(own)
        previous = self._frames
        self._versions, self._flags = versions, flags

        self._update_envelopes(previous, frames)
        self._complete_frames(frames)
        bound_seconds = time.perf_counter() - start
        grow_start = time.perf_counter()
        grown = self._grow(previous, frames)
        resumed = self._resume(frames)
        refine_seconds = time.perf_counter() - grow_start
        started, second_stage, seconds = self._open(frames)
        bound_seconds += seconds[0]
        refine_seconds += seconds[1]
        self._set_aside_out_of_reach(frames)

        self._frames = frames
        self._hits = self.index.nearest(self._rows, self._distances, self.k)
        stats = GrowingSearchStats(
            candidates=self._candidates,
            scored=grown + resumed + started,
            bound_seconds=bound_seconds,
            refine_seconds=refine_seconds,
            second_stage=second_stage,
            grown=grown + resumed,
            started=started,
            resumed=resumed,
        )
        return self._hits, stats

    def _starts_with_last(
        self,
        versions: list[NDArray[np.float64]],
        flags: NDArray[np.bool_] | None,
        own: int | None,
    ) -> bool:
        """Whether the query begins with the last query: at least as long, with the same
        features and flags for the frames the last one had, and stored in the same row."""

        previous = self._frames
        if previous == 0 or own != self._own or len(versions[0]) < previous:
            return False
        same_flags = (flags is None and self._flags is None) or (
            flags is not None
            and self._flags is not None
            and np.array_equal(flags[:previous], self._flags)
        )
        return same_flags and np.array_equal(
            versions[0][:previous], self._versions[0], equal_nan=True
        )

    def _begin(self, own: int | None) -> None:
        """Start again for a query stored in row ``own`` (None if it is not stored): no
        frames, no tables, nothing bounded yet."""

        index = self.index
        stored, features = index.frames, index.features.shape[1]
        self._frames = 0
        self._versions = []
        self._flags = None
        self._hits = []
        self._own = own
        self._closed = ~self._outside
        if own is not None:
            self._closed[own] = True
        self._candidates = int(len(index) - self._closed.sum())
        self._complete_terms = np.zeros((self._version_count, len(index)))
        self._completed_frames = 0
        self._envelopes = []
        self._variable_envelopes = []
        for _ in range(self._version_count):
            if index.variable_weights:
                self._variable_envelopes.append(
                    VariableWeightEnvelope(
                        np.full((stored, features), np.nan),
                        np.full((stored, features), np.nan),
                        np.zeros((stored, len(index.terms)), dtype=np.bool_),
                        np.zeros(stored, dtype=np.bool_),
                        np.zeros(stored, dtype=np.bool_),
                    )
                )
            else:
                self._envelopes.append(
                    (np.full((stored, features), np.nan), np.full((stored, features), np.nan))
                )
        self._rows = np.empty(0, dtype=np.int64)
        self._distances = np.empty(0)
        self._tables = [empty_edges(0, index.distance.window) for _ in range(self._version_count)]
        self._set_aside = SetAsideTables(self._version_count, index.distance.window)

    def _update_envelopes(self, previous: int, frames: int) -> None:
        """Each version's envelope for the frames whose band the new query frames reach."""

        window = self.index.distance.window
        changed = max(0, previous - window)
        reach = max(0, changed - window)  # the first query frame those bands hold
        for v, version in enumerate(self._versions):
            part = version[reach:frames]
            kept = slice(changed - reach, None)
            if self.index.variable_weights:
                flags = None if self._flags is None else self._flags[reach:frames]
                new = variable_weight_envelope(part, self.index.terms, window, flags)
                store = self._variable_envelopes[v]
                store.lower[changed:frames] = new.lower[kept]
                store.upper[changed:frames] = new.upper[kept]
                store.defined[changed:frames] = new.defined[kept]
                store.any_true[changed:frames] = new.any_true[kept]
                store.any_false[changed:frames] = new.any_false[kept]
            else:
                lower, upper = query_envelope(part, window)
                self._envelopes[v][0][changed:frames] = lower[kept]
                self._envelopes[v][1][changed:frames] = upper[kept]

    def _complete_frames(self, frames: int) -> None:
        """Add the bound terms of the stored frames whose band of query frames is now
        complete: every frame up to ``frames - window``."""

        complete = max(0, frames - self.index.distance.window)
        if complete > self._completed_frames:
            terms = self._bound_terms(self._completed_frames, complete)
            for v, version_terms in enumerate(terms):
                self._complete_terms[v] += version_terms
            self._completed_frames = complete

    def _bound_terms(
        self, first: int, last: int, rows: NDArray[np.int64] | None = None
    ) -> list[NDArray[np.float64]]:
        """For each query version, the sum of the bound terms of stored frames ``first``
        to ``last - 1``, for every stored situation or only ``rows``: those frames' part
        of ``FeatureIndex``'s bound (before dividing by the length)."""

        index = self.index
        window = index.distance.window
        frames = slice(first, last)
        threads = self._threads(len(index) if rows is None else len(rows))
        stored = index.features[frames]
        if rows is not None and not index.variable_weights:
            stored = self._gathered(stored, rows)
        sums = []
        for v, version in enumerate(self._versions):
            if index.variable_weights:
                envelope = self._variable_envelopes[v]
                bounds = variable_weight_lower_bounds(
                    version[frames],
                    stored,
                    index.terms,
                    window,
                    query_flags=None if self._flags is None else self._flags[frames],
                    candidate_flags=None if index.flags is None else index.flags[frames],
                    flag_weight=index.flag_weight,
                    envelope=VariableWeightEnvelope(
                        envelope.lower[frames],
                        envelope.upper[frames],
                        envelope.defined[frames],
                        envelope.any_true[frames],
                        envelope.any_false[frames],
                    ),
                    threads=threads,
                    rows=rows,
                )
            else:
                lower, upper = self._envelopes[v]
                bounds = grouped_cost_lower_bounds(
                    version[frames],
                    stored,
                    index.terms,
                    window,
                    envelope=(lower[frames], upper[frames]),
                    threads=threads,
                )
            # The kernels divide by the frame count, which is 1 on every update but the first.
            sums.append(bounds if last - first == 1 else bounds * (last - first))
        return sums

    def _grow(self, previous: int, frames: int) -> int:
        """Grow the tables in use to ``frames`` frames, and keep their distances. Returns
        how many there are."""

        if len(self._rows) == 0:
            for tables in self._tables:
                tables.frames = frames  # no tables: they are as long as any
            return 0
        first = max(0, previous - self.index.distance.window)
        self._distances = self._scores(self._rows, first, frames, self._tables)
        return len(self._rows)

    def _resume(self, frames: int) -> int:
        """Bring back the set-aside tables whose bound is now at most the k-th distance:
        the larger of the table's floor and its complete terms, over the length. They catch
        up on the frames they missed. Returns how many came back."""

        aside = self._set_aside
        if len(aside) == 0:
            return 0
        threshold = kth_distance([self._distances], self.k)
        complete = self._complete_terms[:, aside.rows].min(axis=0)
        back = np.maximum(aside.floors, complete) / frames <= threshold
        if not back.any():
            return 0
        resumed = 0
        for rows, tables in aside.take_back(back):
            first = max(0, tables[0].frames - self.index.distance.window)
            self._add(rows, self._scores(rows, first, frames, tables), tables)
            resumed += len(rows)
        return resumed

    def _open(self, frames: int) -> tuple[int, int, tuple[float, float]]:
        """Score, in increasing order of bound, every situation not scored yet whose bound
        is at most the k-th distance so far, starting its table.

        Returns how many were scored, how many were given the rest of their bound, and
        the seconds spent bounding and scoring.
        """

        bound_start = time.perf_counter()
        threshold = kth_distance([self._distances], self.k)
        if len(self._rows) == 0:  # the first query: everything not excluded, bounded in place
            rows = np.flatnonzero(~self._closed)
            bounds = self._bounds_everywhere(frames)[rows]
            given_rest = len(rows)
        else:
            rows = self._within_complete_terms(frames, threshold)
            given_rest = len(rows)
            bounds = self._whole_bounds(rows, frames)
            keep = bounds <= threshold
            rows, bounds = rows[keep], bounds[keep]
        bound_seconds = time.perf_counter() - bound_start

        score_start = time.perf_counter()
        started = 0
        done = np.zeros(len(rows), dtype=np.bool_)
        if len(self._rows) == 0 and len(rows):
            first = min(len(rows), FIRST_SCORED_PER_NEIGHBOUR * self.k)
            initial = np.argpartition(bounds, first - 1)[:first]
            self._start(rows[initial], frames)
            done[initial] = True
            started += len(initial)
            threshold = kth_distance([self._distances], self.k)
        remaining = np.flatnonzero(~done & (bounds <= threshold))
        remaining = remaining[np.argsort(bounds[remaining], kind="stable")]
        for begin in range(0, len(remaining), self.index.batch):
            chunk = remaining[begin : begin + self.index.batch]
            chunk = chunk[bounds[chunk] <= threshold]
            if len(chunk) == 0:
                break  # sorted by bound: nothing later can pass either
            self._start(rows[chunk], frames)
            started += len(chunk)
            threshold = kth_distance([self._distances], self.k)
        return started, given_rest, (bound_seconds, time.perf_counter() - score_start)

    def _within_complete_terms(self, frames: int, threshold: float) -> NDArray[np.int64]:
        """The rows not scored or excluded whose complete terms, as a bound, are at most
        ``threshold``: one compiled pass over the index."""

        threads = self.index.threads
        if threads > 1:
            numba.set_num_threads(threads)
        chunks = 1 if threads == 1 else threads * CHUNKS_PER_THREAD
        return _unopened_within(self._complete_terms, self._closed, frames, threshold, chunks)

    def _bounds_everywhere(self, frames: int) -> NDArray[np.float64]:
        """``FeatureIndex``'s bound at ``frames`` frames for every stored situation: its
        complete terms plus the terms of the frames whose band is not complete yet."""

        totals = list(self._complete_terms)
        if self._completed_frames < frames:
            rest = self._bound_terms(self._completed_frames, frames)
            totals = [complete + part for complete, part in zip(totals, rest, strict=True)]
        bounds: NDArray[np.float64] = np.minimum.reduce(totals) / frames
        return bounds

    def _whole_bounds(self, rows: NDArray[np.int64], frames: int) -> NDArray[np.float64]:
        """``FeatureIndex``'s bound for ``rows`` at ``frames`` frames: the complete terms
        kept, plus the terms of the frames whose band is not complete yet."""

        if len(rows) > GATHERED_AT_MOST * len(self.index):
            return self._bounds_everywhere(frames)[rows]
        total = self._complete_terms[:, rows]
        if self._completed_frames < frames:
            rest = self._bound_terms(self._completed_frames, frames, rows)
            for v, version_rest in enumerate(rest):
                total[v] += version_rest
        bounds: NDArray[np.float64] = total.min(axis=0) / frames
        return bounds

    def _start(self, rows: NDArray[np.int64], frames: int) -> None:
        """Score ``rows`` at ``frames`` frames, keeping their DTW tables to grow later."""

        tables = [empty_edges(len(rows), self.index.distance.window) for _ in self._versions]
        self._add(rows, self._scores(rows, 0, frames, tables), tables)
        self._closed[rows] = True

    def _add(
        self, rows: NDArray[np.int64], distances: NDArray[np.float64], tables: list[TableEdges]
    ) -> None:
        """Put ``rows``, their distances and tables, all at the current length, in use."""

        self._rows = np.concatenate([self._rows, rows])
        self._distances = np.concatenate([self._distances, distances])
        self._tables = [old.joined(new) for old, new in zip(self._tables, tables, strict=True)]

    def _set_aside_out_of_reach(self, frames: int) -> None:
        """Set aside the tables in use whose floor keeps them above the k-th distance for at
        least another window of frames. Every cell of a longer table adds a non-negative
        cost to one of its edge cells, so its distance at any later length is at least its
        floor over that length. (A table nearer the threshold stays in use, so as not to be
        set aside and brought back frame after frame.)"""

        threshold = kth_distance([self._distances], self.k)
        floors = np.minimum.reduce([version.cells.min(axis=0) for version in self._tables])
        out = floors / (frames + self.index.distance.window) > threshold
        if not out.any():
            return
        aside, kept = np.flatnonzero(out), np.flatnonzero(~out)
        tables = [version.take(aside) for version in self._tables]
        self._set_aside.add(self._rows[aside], tables, floors[aside])
        self._rows, self._distances = self._rows[kept], self._distances[kept]
        self._tables = [version.take(kept) for version in self._tables]

    def _scores(
        self, rows: NDArray[np.int64], first: int, frames: int, tables: list[TableEdges]
    ) -> NDArray[np.float64]:
        """Grow each version's ``tables`` of ``rows``, from stored frame ``first`` on, to
        ``frames`` frames, and return the distances: the nearer version's, as
        ``FeatureIndex`` scores them."""

        index = self.index
        candidates = self._gathered(index.features[first:frames], rows)
        candidate_flags = None if index.flags is None else index.flags[first:frames][:, rows]
        distances = nearer(
            [
                grow_tables(
                    version,
                    candidates,
                    version_tables,
                    index.terms,
                    index.distance.window,
                    query_flags=self._flags,
                    candidate_flags=candidate_flags,
                    flag_weight=index.flag_weight,
                    threads=self._threads(len(rows)),
                )
                for version, version_tables in zip(self._versions, tables, strict=True)
            ]
        )
        bad = ~np.isfinite(distances) | (distances < 0)
        if bad.any():
            key = index.keys[int(rows[np.flatnonzero(bad)[0]])]
            raise ValueError(f"distance to {key} is not finite and >= 0")
        return distances

    def _gathered(
        self, stored: NDArray[np.float64], rows: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``stored[:, :, rows]``, on the index's threads as ``FeatureIndex`` gathers."""

        if self._threads(len(rows)) == 1:
            return stored[:, :, rows]
        return gather_rows(stored, np.ascontiguousarray(rows, dtype=np.int64))

    def _threads(self, rows: int) -> int:
        """The index's threads for a kernel call over ``rows`` situations, or one thread
        for a call too small to be worth starting them."""

        return self.index.threads if rows >= PARALLEL_AT_LEAST else 1


@numba.njit(cache=True, parallel=True)
def _unopened_within(
    complete: NDArray[np.float64],
    closed: NDArray[np.bool_],
    frames: int,
    threshold: float,
    chunks: int,
) -> NDArray[np.int64]:
    """The rows not ``closed`` whose complete terms, as a bound (the smallest version's sum
    divided by ``frames``), are at most ``threshold``, in increasing order.

    One pass over the index in ``chunks`` parallel ranges, counting, then a second writing
    each range's rows at its offset; the test is the same in both.
    """

    versions, count = complete.shape
    size = (count + chunks - 1) // chunks
    found = np.zeros(chunks + 1, dtype=np.int64)
    for c in numba.prange(chunks):
        for row in range(c * size, min(count, (c + 1) * size)):
            if not closed[row]:
                bound = complete[0, row]
                for v in range(1, versions):
                    bound = min(bound, complete[v, row])
                if bound / frames <= threshold:
                    found[c + 1] += 1
    offsets = np.cumsum(found)
    rows = np.empty(offsets[-1], dtype=np.int64)
    for c in numba.prange(chunks):
        at = offsets[c]
        for row in range(c * size, min(count, (c + 1) * size)):
            if not closed[row]:
                bound = complete[0, row]
                for v in range(1, versions):
                    bound = min(bound, complete[v, row])
                if bound / frames <= threshold:
                    rows[at] = row
                    at += 1
    return rows
