"""A k-nearest-neighbour index: every situation's features computed once, searched exactly.

``FeatureIndex.build(distance, situations)`` stores each situation's per-frame features in one
array laid out for the compiled kernels. ``search(query, k, exclude_match=...)`` returns exactly
what ``BruteForceRetriever`` would, but uses the distance's lower bound to skip scoring most
situations.

``prefix(frames)`` is the same index over each situation's first ``frames`` frames.

For a mirror-invariant distance (``distance_similarity_functions.mirror``) the query and its
mirror image are both compared, and every bound and distance is the smaller of the two.

Why the pruning is exact, memory use, flags and threads: ``docs/methods/feature_index.md``.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.base import FlaggedGroupedCostDistance, GroupedCostDistance
from distance_similarity_functions.dtw.banded import CostTerm, grouped_cost_dtw
from distance_similarity_functions.dtw.lower_bounds import grouped_cost_lower_bounds
from distance_similarity_functions.dtw.threads import check_threads
from distance_similarity_functions.dtw.weighted_mean_bounds import (
    always_active_lower_bounds,
    variable_weight_lower_bounds,
)
from distance_similarity_functions.mirror import nearer, query_versions
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .base import check_k, check_positive_integer, check_prefix_frames

DEFAULT_BATCH = 256  # situations scored exactly per kernel call
BUILD_BLOCK = 4096  # situations featurised before each copy into the index
FIRST_SCORED_PER_NEIGHBOUR = 2  # lowest-bound candidates scored first, per k, for a first threshold


@dataclass(frozen=True)
class IndexHit:
    key: SituationKey
    distance: float


@dataclass(frozen=True)
class IndexSearchStats:
    candidates: int  # stored situations not excluded
    scored: int  # candidates whose exact distance was computed
    bound_seconds: float  # step 1
    refine_seconds: float  # steps 2-3
    second_stage: int = 0  # candidates also given the exact variable-weight bound
    bounded: int | None = None  # candidates given their own lower bound (None: all of them)

    @property
    def pruned_fraction(self) -> float:
        return 0.0 if self.candidates == 0 else 1.0 - self.scored / self.candidates


class ScoredSituations:
    """The stored situations a search has scored exactly so far, by row, and their distances."""

    def __init__(self, k: int) -> None:
        self.k = k
        self._rows: list[NDArray[np.int64]] = []
        self._distances: list[NDArray[np.float64]] = []

    def __len__(self) -> int:
        return sum(len(rows) for rows in self._rows)

    @property
    def rows(self) -> NDArray[np.int64]:
        return np.concatenate(self._rows) if self._rows else np.empty(0, dtype=np.int64)

    @property
    def distances(self) -> NDArray[np.float64]:
        return np.concatenate(self._distances) if self._distances else np.empty(0)

    def add(self, rows: NDArray[np.int64], distances: NDArray[np.float64]) -> None:
        self._rows.append(rows)
        self._distances.append(distances)

    def threshold(self) -> float:
        """The k-th smallest distance so far: a situation bounded above it is not among the k
        nearest (inf while fewer than k are scored)."""

        return kth_distance(self._distances, self.k)


class FeatureIndex:
    """Stored features of a corpus, for exact k-NN under one ``GroupedCostDistance``."""

    def __init__(
        self,
        distance: GroupedCostDistance,
        features: NDArray[np.float64],
        keys: Sequence[SituationKey],
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
        flags: NDArray[np.bool_] | None = None,
    ) -> None:
        """Use ``build``; this takes features already laid out as (n, F, N), and for a
        ``FlaggedGroupedCostDistance`` the flags as (n, N)."""

        if features.ndim != 3 or features.shape[2] != len(keys) or features.dtype != np.float64:
            raise ValueError(f"expected float64 features (n, F, {len(keys)}), got {features.shape}")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate situation keys in the index")
        check_positive_integer("batch", batch)
        check_threads(threads)
        flagged = isinstance(distance, FlaggedGroupedCostDistance)
        if flagged != (flags is not None):
            raise ValueError("give flags exactly when the distance has them")
        if flags is not None and flags.shape != (features.shape[0], len(keys)):
            raise ValueError(
                f"expected flags ({features.shape[0]}, {len(keys)}), got {flags.shape}"
            )
        self.distance = distance
        self.threads = threads
        self.flags = None if flags is None else np.ascontiguousarray(flags, dtype=np.bool_)
        self.flag_weight = (
            distance.flag_weight if isinstance(distance, FlaggedGroupedCostDistance) else 0.0
        )
        self.features = np.ascontiguousarray(features)
        self.keys: tuple[SituationKey, ...] = tuple(keys)
        self.batch = batch
        self.terms: list[CostTerm] = distance.cost_terms(features.shape[1])
        self.variable_weights = self.flags is not None or any(
            term.kind == "rms_if_defined" for term in self.terms
        )
        self._row = {key: i for i, key in enumerate(self.keys)}
        matches = sorted({m for m, _ in self.keys})
        self._match_code = {m: i for i, m in enumerate(matches)}
        self._matches = np.array([self._match_code[m] for m, _ in self.keys], dtype=np.int64)
        self._prefixes: dict[int, FeatureIndex] = {}

    @classmethod
    def build(
        cls,
        distance: GroupedCostDistance,
        situations: Iterable[Situation],
        size: int | None = None,
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
    ) -> FeatureIndex:
        """Featurise ``situations`` once. ``size``, if given, is how many there are.

        With ``size`` the features are written straight into one preallocated array (use
        it for large generated corpora); without it the situations are read into a list
        first. Every situation must have the same number of frames.
        """

        items = list(situations) if size is None else situations
        count = len(items) if isinstance(items, list) else size
        assert count is not None
        if count < 1:
            raise ValueError("an index needs at least one situation")
        keys: list[SituationKey] = []
        features: NDArray[np.float64] | None = None
        flags: NDArray[np.bool_] | None = None
        flagged = isinstance(distance, FlaggedGroupedCostDistance)
        block: list[NDArray[np.float64]] = []
        flag_block: list[NDArray[np.bool_]] = []

        def flush() -> None:
            assert features is not None
            start = len(keys) - len(block)
            features[:, :, start : len(keys)] = np.stack(block, axis=-1)
            block.clear()
            if flags is not None:
                flags[:, start : len(keys)] = np.stack(flag_block, axis=-1)
                flag_block.clear()

        for situation in items:
            values, situation_flags = _frame_features_and_flags(distance, situation)
            if situation_flags is not None:
                flag_block.append(situation_flags)
            if features is None:
                features = np.empty((*values.shape, count))
                flags = np.empty((values.shape[0], count), dtype=np.bool_) if flagged else None
            elif values.shape != features.shape[:2]:
                raise ValueError(
                    f"{situation_key(situation)}: features {values.shape}, expected "
                    f"{features.shape[:2]} (every situation needs the same length)"
                )
            if len(keys) == count:
                raise ValueError(f"more than size={count} situations")
            keys.append(situation_key(situation))
            block.append(values)
            if len(block) == BUILD_BLOCK:
                flush()
        if block:
            flush()
        if features is None or len(keys) != count:
            raise ValueError(f"expected {count} situations, got {len(keys)}")
        return cls(distance, features, keys, batch, threads, flags)

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def frames(self) -> int:
        """How many frames each stored situation (and so each query) has."""

        return int(self.features.shape[0])

    @property
    def nbytes(self) -> int:
        """Memory held by the stored features."""

        return int(self.features.nbytes)

    def prefix(self, frames: int) -> FeatureIndex:
        """This index cut to each stored situation's first ``frames`` frames.

        Searching it with a ``frames``-long query is exact (``docs/methods/feature_index.md``).
        The stored features are shared, not copied, and each length is made once.
        """

        check_prefix_frames(frames, self.frames)
        if frames == self.frames:
            return self
        if frames not in self._prefixes:
            # A shallow copy shares the keys and lookups (so this is O(1), not O(N)); the
            # leading-axis slices of C-ordered arrays are C-ordered views.
            cut = copy.copy(self)
            cut.cut_to(frames)
            cut._prefixes = {}
            self._prefixes[frames] = cut
        return self._prefixes[frames]

    def cut_to(self, frames: int) -> None:
        """Keep only the first ``frames`` frames of everything stored per frame (views)."""

        self.features = self.features[:frames]
        self.flags = None if self.flags is None else self.flags[:frames]

    def search(self, query: Situation, k: int, exclude_match: str | None = None) -> list[IndexHit]:
        return self.search_with_stats(query, k, exclude_match)[0]

    def search_with_stats(
        self, query: Situation, k: int, exclude_match: str | None = None
    ) -> tuple[list[IndexHit], IndexSearchStats]:
        """The k nearest stored situations to ``query``, nearest first.

        The query itself (by key, if stored) and every situation of ``exclude_match``
        are left out, as are no others.
        """

        check_k(k)
        start = time.perf_counter()
        versions, query_flags, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return [], IndexSearchStats(0, 0, time.perf_counter() - start, 0.0)

        bounds = self._bounds(versions)[candidates]
        bounded = time.perf_counter()

        scored = ScoredSituations(k)
        first = min(len(candidates), FIRST_SCORED_PER_NEIGHBOUR * k)
        if first < len(candidates):
            initial = np.argpartition(bounds, first - 1)[:first]
        else:
            initial = np.arange(len(candidates))
        self._score(versions, query_flags, candidates[initial], scored)
        done = np.zeros(len(candidates), dtype=np.bool_)
        done[initial] = True
        second_stage, second_seconds = self._refine(
            versions, query_flags, candidates, bounds, done, scored
        )

        hits = self.nearest(scored.rows, scored.distances, k)
        stats = IndexSearchStats(
            candidates=len(candidates),
            scored=len(scored),
            bound_seconds=bounded - start + second_seconds,
            refine_seconds=time.perf_counter() - bounded - second_seconds,
            second_stage=second_stage,
        )
        return hits, stats

    def _refine(
        self,
        versions: list[NDArray[np.float64]],
        query_flags: NDArray[np.bool_] | None,
        candidates: NDArray[np.int64],
        bounds: NDArray[np.float64],
        done: NDArray[np.bool_],
        scored: ScoredSituations,
    ) -> tuple[int, float]:
        """Steps 2-3 after the first scores: score, in increasing order of bound, every
        candidate not ``done`` whose bound is at most the k-th distance so far.

        Returns how many candidates got the exact variable-weight bound, and its time.
        """

        threshold = scored.threshold()
        remaining = np.flatnonzero(~done & (bounds <= threshold))
        second_stage = 0
        second_seconds = 0.0
        if self.variable_weights and len(remaining):
            # The first bound was the cheap one; give what it kept the exact one too.
            second_stage_start = time.perf_counter()
            tighter = self._variable_bounds(versions, query_flags, candidates[remaining])
            bounds[remaining] = np.maximum(bounds[remaining], tighter)  # both are bounds
            second_stage = len(remaining)
            second_seconds = time.perf_counter() - second_stage_start
            remaining = remaining[bounds[remaining] <= threshold]
        remaining = remaining[np.argsort(bounds[remaining], kind="stable")]
        for begin in range(0, len(remaining), self.batch):
            chunk = remaining[begin : begin + self.batch]
            chunk = chunk[bounds[chunk] <= threshold]
            if len(chunk) == 0:
                break  # sorted by bound: nothing later can pass either
            self._score(versions, query_flags, candidates[chunk], scored)
            threshold = scored.threshold()
        return second_stage, second_seconds

    def exhaustive_search(
        self, query: Situation, k: int, exclude_match: str | None = None
    ) -> list[IndexHit]:
        """``search`` without pruning: every candidate scored. The reference for checks."""

        check_k(k)
        versions, query_flags, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return []
        scored = ScoredSituations(k)
        self._score(versions, query_flags, candidates, scored)
        return self.nearest(scored.rows, scored.distances, k)

    def _query(
        self, query: Situation, exclude_match: str | None
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.bool_] | None, NDArray[np.int64]]:
        """The query's features (and its mirror image's, for a mirror-invariant distance),
        its flags (None without), and the rows it is searched against."""

        versions, query_flags = self.query_features(query)
        allowed = self.outside_match(exclude_match)
        own = self.row_of(situation_key(query))
        if own is not None:
            allowed[own] = False
        return versions, query_flags, np.flatnonzero(allowed)

    def outside_match(self, match_id: str | None) -> NDArray[np.bool_]:
        """(N,) whether each stored situation is from a match other than ``match_id``
        (every one, for None)."""

        allowed = np.ones(len(self), dtype=np.bool_)
        if match_id is not None and match_id in self._match_code:
            allowed &= self._matches != self._match_code[match_id]
        return allowed

    def row_of(self, key: SituationKey) -> int | None:
        """Where the situation ``key`` is stored, or None if it is not."""

        return self._row.get(key)

    def query_features(
        self, query: Situation
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.bool_] | None]:
        """The query's features (and its mirror image's, for a mirror-invariant distance)
        and its flags (None without)."""

        query_features, query_flags = _frame_features_and_flags(self.distance, query)
        if query_features.shape != self.features.shape[:2]:
            raise ValueError(
                f"query features {query_features.shape}, index has {self.features.shape[:2]}"
            )
        return query_versions(query_features, self.distance.mirror_columns), query_flags

    def _bounds(self, versions: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        """A lower bound on the distance from the query to every stored situation.

        For a variable-weight distance this is the cheap always-active bound; the search
        then gives the exact variable-weight bound (``_variable_bounds``) only to what it
        keeps.
        """

        window = self.distance.window
        if not self.variable_weights:
            return nearer(
                [
                    grouped_cost_lower_bounds(
                        query_features, self.features, self.terms, window, threads=self.threads
                    )
                    for query_features in versions
                ]
            )
        return nearer(
            [
                always_active_lower_bounds(
                    query_features,
                    self.features,
                    self.terms,
                    window,
                    flag_weight=self.flag_weight,
                    has_flags=self.flags is not None,
                    threads=self.threads,
                )
                for query_features in versions
            ]
        )

    def _variable_bounds(
        self,
        versions: list[NDArray[np.float64]],
        query_flags: NDArray[np.bool_] | None,
        rows: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """``weighted_mean_bounds.variable_weight_lower_bounds`` for the stored ``rows``."""

        return nearer(
            [
                variable_weight_lower_bounds(
                    query_features,
                    self.features,
                    self.terms,
                    self.distance.window,
                    query_flags=query_flags,
                    candidate_flags=self.flags,
                    flag_weight=self.flag_weight,
                    threads=self.threads,
                    rows=rows,
                )
                for query_features in versions
            ]
        )

    def nearest(
        self, rows: NDArray[np.int64], values: NDArray[np.float64], k: int
    ) -> list[IndexHit]:
        """The k best scored rows: ascending distance, ties by (match_id, id)."""

        threshold = kth_distance([values], k)
        contenders = np.flatnonzero(values <= threshold)  # the top k, plus any ties
        order = sorted(contenders, key=lambda i: (values[i], self.keys[rows[i]]))[:k]
        return [IndexHit(self.keys[rows[i]], float(values[i])) for i in order]

    def check_distances(self, rows: NDArray[np.int64], distances: NDArray[np.float64]) -> None:
        """Raise unless the distances to the stored ``rows`` are all finite and >= 0."""

        bad = ~np.isfinite(distances) | (distances < 0)
        if bad.any():
            key = self.keys[int(rows[np.flatnonzero(bad)[0]])]
            raise ValueError(f"distance to {key} is not finite and >= 0")

    def _score(
        self,
        versions: list[NDArray[np.float64]],
        query_flags: NDArray[np.bool_] | None,
        rows: NDArray[np.int64],
        scored: ScoredSituations,
    ) -> None:
        """Add the stored ``rows`` and their exact distances to ``scored``, a batch at a time."""

        for begin in range(0, len(rows), self.batch):
            chunk = rows[begin : begin + self.batch]
            gathered = (
                self.features[:, :, chunk]
                if self.threads == 1
                else gather_rows(self.features, np.ascontiguousarray(chunk, np.int64))
            )
            values = nearer(
                [
                    self._scored_chunk(query_features, query_flags, gathered, chunk)
                    for query_features in versions
                ]
            )
            self.check_distances(chunk, values)
            scored.add(chunk, values)

    def _scored_chunk(
        self,
        query_features: NDArray[np.float64],
        query_flags: NDArray[np.bool_] | None,
        gathered: NDArray[np.float64],
        chunk: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """The exact distance from one version of the query to the ``gathered`` rows."""

        if query_flags is None or self.flags is None:
            return grouped_cost_dtw(
                query_features, gathered, self.terms, self.distance.window, threads=self.threads
            )
        return grouped_cost_dtw(
            query_features,
            gathered,
            self.terms,
            self.distance.window,
            query_flags=query_flags,
            candidate_flags=self.flags[:, chunk],
            flag_weight=self.flag_weight,
            threads=self.threads,
        )


def _frame_features_and_flags(
    distance: GroupedCostDistance, situation: Situation
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None]:
    """A situation's per-frame features, and its carrier flags (None for an unflagged distance)."""

    if isinstance(distance, FlaggedGroupedCostDistance):
        raw, raw_flags = distance.frame_features_and_flags(situation)
        return np.asarray(raw, dtype=np.float64), np.asarray(raw_flags, dtype=np.bool_)
    return np.asarray(distance.frame_features(situation), dtype=np.float64), None


def kth_distance(values: list[NDArray[np.float64]], k: int) -> float:
    """The k-th smallest distance scored so far (inf while fewer than k are scored)."""

    flat = np.concatenate(values) if values else np.empty(0)
    return float(np.partition(flat, k - 1)[k - 1]) if len(flat) >= k else float("inf")


@numba.njit(cache=True, parallel=True)
def gather_rows(features: NDArray[np.float64], rows: NDArray[np.int64]) -> NDArray[np.float64]:
    """``features[:, :, rows]``, copied on several threads.

    A stored situation's values are a whole index-width apart in memory, so gathering one
    misses the cache for almost every value; threads overlap those misses.
    """

    n, width = features.shape[0], features.shape[1]
    out = np.empty((n, width, len(rows)))
    for p in numba.prange(len(rows)):
        r = rows[p]
        for j in range(n):
            for f in range(width):
                out[j, f, p] = features[j, f, r]
    return out
