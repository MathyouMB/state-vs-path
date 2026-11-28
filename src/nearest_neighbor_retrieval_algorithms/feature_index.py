"""A k-nearest-neighbour index: every situation's features computed once, searched exactly.

``FeatureIndex.build(distance, situations)`` computes each situation's per-frame
features with a ``GroupedCostDistance`` (``ball``, ``multi_agent`` or ``interaction``) and stores them all
in one float64 array, laid out the way the compiled kernels read candidates
((frames, features, situations)). The situations themselves are not kept, so the index
can be built from a generator far larger than memory would hold as ``Situation``s.

``search(query, k, exclude_match=...)`` is exact: it returns the same neighbours, with the
same distances and in the same order, as ``BruteForceRetriever`` on the corpus without
the query and the excluded match. It uses the distance's lower bound
(``distance_similarity_functions.lower_bounds``, or ``weighted_mean_bounds``; see Flags)
to avoid scoring most of them:

1. Bound every stored situation from below (one pass over the stored features). For a
   variable-weight distance (``interaction``) this first bound is the cheap
   ``always_active_lower_bounds``, and after step 2 the exact variable-weight bound is
   computed only for the situations it could not rule out.
2. Score the ``2k`` situations with the smallest bounds exactly; the k-th smallest
   distance so far is a threshold.
3. Score, in increasing order of bound and in batches, only the situations whose bound
   is at most the threshold, lowering the threshold as better neighbours are found.

A situation never scored has a bound above the final threshold, so its distance is
strictly larger than the k-th neighbour's: it can neither enter the result nor change
the order of ties (ties are broken by (match_id, id), as in brute force). Distances are
computed by the same kernel, on the same features, as the distance's ``distances_to``,
so they are identical, not just close.

Memory: n x F x 8 bytes per situation (for 125 frames, 2 KB for ``ball`` and 13 KB for
``multi_agent``; 13 GB for a million ``multi_agent`` situations).

Flags: for a ``FlaggedGroupedCostDistance`` (``interaction``), each situation's per-frame
flags (is a ball carrier assigned) are stored too, (n, N) booleans, and passed to the
distance and bound kernels. A distance whose cost terms switch on and off
(``"rms_if_defined"``) or that has flags is bounded by
``weighted_mean_bounds.variable_weight_lower_bounds``; the others by
``lower_bounds.grouped_cost_lower_bounds``. NaN in an ``"rms_if_defined"`` column is a
legitimate "undefined" value there, as in the distance itself.

Prefixes: ``prefix(frames)`` is the same index over each stored situation's first
``frames`` frames (a view of the stored features, not a copy), for searching with a query
that is only that long so far: a possession still unfolding (P4-c). It is exact for the
distances here because their per-frame features are causal (each frame's features depend
only on that frame and earlier ones: fixed scales, a backward velocity lag), so the first
``frames`` rows of a stored situation's features are the features of its first
``frames`` frames.

Threads: step 1, bounding every stored situation, is most of a query's time on a large
index; ``threads`` > 1 runs it on that many threads (``lower_bounds``), with identical
results. Steps 2-3 stay on one thread. The default, 1, suits callers that already run
in parallel processes.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.banded_dtw import CostTerm, grouped_cost_dtw
from distance_similarity_functions.base import FlaggedGroupedCostDistance, GroupedCostDistance
from distance_similarity_functions.lower_bounds import check_threads, grouped_cost_lower_bounds
from distance_similarity_functions.weighted_mean_bounds import (
    always_active_lower_bounds,
    variable_weight_lower_bounds,
)
from soccer_situation_domain.situation import Situation

from .brute_force import check_k, situation_key

Key = tuple[str, str]  # (match_id, situation id)

DEFAULT_BATCH = 256  # situations scored exactly per kernel call
_BUILD_BLOCK = 4096  # situations featurised before each copy into the index


@dataclass(frozen=True)
class IndexHit:
    key: Key
    distance: float


@dataclass(frozen=True)
class IndexSearchStats:
    candidates: int  # stored situations not excluded
    scored: int  # candidates whose exact distance was computed
    bound_seconds: float  # step 1
    refine_seconds: float  # steps 2-3
    second_stage: int = 0  # candidates also given the exact variable-weight bound

    @property
    def pruned_fraction(self) -> float:
        return 0.0 if self.candidates == 0 else 1.0 - self.scored / self.candidates


class FeatureIndex:
    """Stored features of a corpus, for exact k-NN under one ``GroupedCostDistance``."""

    def __init__(
        self,
        distance: GroupedCostDistance,
        features: NDArray[np.float64],
        keys: Sequence[Key],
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
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError(f"batch must be a positive integer, got {batch!r}")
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
        self.keys: tuple[Key, ...] = tuple(keys)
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
        keys: list[Key] = []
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
            if isinstance(distance, FlaggedGroupedCostDistance):
                raw, raw_flags = distance.frame_features_and_flags(situation)
                flag_block.append(np.asarray(raw_flags, dtype=np.bool_))
            else:
                raw = distance.frame_features(situation)
            values = np.asarray(raw, dtype=np.float64)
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
            if len(block) == _BUILD_BLOCK:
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

    def prefix(self, frames: int) -> FeatureIndex:
        """This index cut to each stored situation's first ``frames`` frames.

        Searching it with a ``frames``-long query is exact (see Prefixes above). The
        stored features are shared, not copied, and each length is made once.
        """

        if isinstance(frames, bool) or not isinstance(frames, int):
            raise ValueError(f"frames must be an integer, got {frames!r}")
        if not 1 <= frames <= self.frames:
            raise ValueError(f"frames must be in 1..{self.frames}, got {frames}")
        if frames == self.frames:
            return self
        if frames not in self._prefixes:
            # A shallow copy shares the keys and lookups (so this is O(1), not O(N)); the
            # leading-axis slices of C-ordered arrays are C-ordered views.
            cut = copy.copy(self)
            cut.features = self.features[:frames]
            cut.flags = None if self.flags is None else self.flags[:frames]
            cut._prefixes = {}
            self._prefixes[frames] = cut
        return self._prefixes[frames]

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
        q, qf, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return [], IndexSearchStats(0, 0, time.perf_counter() - start, 0.0)

        bounds = self._bounds(q)[candidates]
        bounded = time.perf_counter()

        scored_rows: list[NDArray[np.int64]] = []
        scored_values: list[NDArray[np.float64]] = []
        first = min(len(candidates), 2 * k)  # enough for a tight first threshold
        nearest_bounds = np.argpartition(bounds, first - 1)[:first] if first < len(bounds) else None
        initial = np.arange(len(candidates)) if nearest_bounds is None else nearest_bounds
        self._score(q, qf, candidates[initial], scored_rows, scored_values)
        threshold = _kth(scored_values, k)

        done = np.zeros(len(candidates), dtype=np.bool_)
        done[initial] = True
        remaining = np.flatnonzero(~done & (bounds <= threshold))
        second_stage = 0
        second_seconds = 0.0
        if self.variable_weights and len(remaining):
            # The first bound was the cheap one; give what it kept the exact one too.
            t = time.perf_counter()
            tighter = self._variable_bounds(q, qf, candidates[remaining])
            bounds[remaining] = np.maximum(bounds[remaining], tighter)  # both are bounds
            second_stage = len(remaining)
            second_seconds = time.perf_counter() - t
            remaining = remaining[bounds[remaining] <= threshold]
        remaining = remaining[np.argsort(bounds[remaining], kind="stable")]
        for begin in range(0, len(remaining), self.batch):
            chunk = remaining[begin : begin + self.batch]
            chunk = chunk[bounds[chunk] <= threshold]
            if len(chunk) == 0:
                break  # sorted by bound: nothing later can pass either
            self._score(q, qf, candidates[chunk], scored_rows, scored_values)
            threshold = _kth(scored_values, k)

        rows = np.concatenate(scored_rows)
        hits = self._nearest(rows, np.concatenate(scored_values), k)
        stats = IndexSearchStats(
            candidates=len(candidates),
            scored=len(rows),
            bound_seconds=bounded - start + second_seconds,
            refine_seconds=time.perf_counter() - bounded - second_seconds,
            second_stage=second_stage,
        )
        return hits, stats

    def exhaustive_search(
        self, query: Situation, k: int, exclude_match: str | None = None
    ) -> list[IndexHit]:
        """``search`` without pruning: every candidate scored. The reference for checks."""

        check_k(k)
        q, qf, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return []
        rows: list[NDArray[np.int64]] = []
        values: list[NDArray[np.float64]] = []
        self._score(q, qf, candidates, rows, values)
        return self._nearest(np.concatenate(rows), np.concatenate(values), k)

    def _query(
        self, query: Situation, exclude_match: str | None
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None, NDArray[np.int64]]:
        """The query's features and flags (None without), and the rows it is searched
        against."""

        qf: NDArray[np.bool_] | None = None
        if isinstance(self.distance, FlaggedGroupedCostDistance):
            raw, raw_flags = self.distance.frame_features_and_flags(query)
            qf = np.asarray(raw_flags, dtype=np.bool_)
        else:
            raw = self.distance.frame_features(query)
        q = np.asarray(raw, dtype=np.float64)
        if q.shape != self.features.shape[:2]:
            raise ValueError(f"query features {q.shape}, index has {self.features.shape[:2]}")
        allowed = np.ones(len(self), dtype=np.bool_)
        if exclude_match is not None and exclude_match in self._match_code:
            allowed &= self._matches != self._match_code[exclude_match]
        own = self._row.get(situation_key(query))
        if own is not None:
            allowed[own] = False
        return q, qf, np.flatnonzero(allowed)

    def _bounds(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """A lower bound on the distance from the query to every stored situation.

        For a variable-weight distance this is the cheap always-active bound; the search
        then gives the exact variable-weight bound (``_variable_bounds``) only to what it
        keeps.
        """

        window = self.distance.window
        if not self.variable_weights:
            return grouped_cost_lower_bounds(
                q, self.features, self.terms, window, threads=self.threads
            )
        return always_active_lower_bounds(
            q,
            self.features,
            self.terms,
            window,
            flag_weight=self.flag_weight,
            has_flags=self.flags is not None,
            threads=self.threads,
        )

    def _variable_bounds(
        self, q: NDArray[np.float64], qf: NDArray[np.bool_] | None, rows: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """``weighted_mean_bounds.variable_weight_lower_bounds`` for the stored ``rows``."""

        return variable_weight_lower_bounds(
            q,
            self.features,
            self.terms,
            self.distance.window,
            query_flags=qf,
            candidate_flags=self.flags,
            flag_weight=self.flag_weight,
            threads=self.threads,
            rows=rows,
        )

    def _nearest(
        self, rows: NDArray[np.int64], values: NDArray[np.float64], k: int
    ) -> list[IndexHit]:
        """The k best scored rows: ascending distance, ties by (match_id, id)."""

        threshold = _kth([values], k)
        contenders = np.flatnonzero(values <= threshold)  # the top k, plus any ties
        order = sorted(contenders, key=lambda i: (values[i], self.keys[rows[i]]))[:k]
        return [IndexHit(self.keys[rows[i]], float(values[i])) for i in order]

    def _score(
        self,
        q: NDArray[np.float64],
        qf: NDArray[np.bool_] | None,
        rows: NDArray[np.int64],
        scored_rows: list[NDArray[np.int64]],
        scored_values: list[NDArray[np.float64]],
    ) -> None:
        for begin in range(0, len(rows), self.batch):
            chunk = rows[begin : begin + self.batch]
            gathered = (
                self.features[:, :, chunk]
                if self.threads == 1
                else _gather_parallel(self.features, np.ascontiguousarray(chunk, np.int64))
            )
            if qf is None or self.flags is None:
                values = grouped_cost_dtw(
                    q, gathered, self.terms, self.distance.window, threads=self.threads
                )
            else:
                values = grouped_cost_dtw(
                    q,
                    gathered,
                    self.terms,
                    self.distance.window,
                    query_flags=qf,
                    candidate_flags=self.flags[:, chunk],
                    flag_weight=self.flag_weight,
                    threads=self.threads,
                )
            bad = ~np.isfinite(values) | (values < 0)
            if bad.any():
                key = self.keys[int(chunk[np.flatnonzero(bad)[0]])]
                raise ValueError(f"distance to {key} is not finite and >= 0")
            scored_rows.append(chunk)
            scored_values.append(values)


def _kth(values: list[NDArray[np.float64]], k: int) -> float:
    """The k-th smallest distance scored so far (inf while fewer than k are scored)."""

    flat = np.concatenate(values)
    return float(np.partition(flat, k - 1)[k - 1]) if len(flat) >= k else float("inf")


@numba.njit(cache=True, parallel=True)
def _gather_parallel(features: NDArray[np.float64], rows: NDArray[np.int64]) -> NDArray[np.float64]:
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
