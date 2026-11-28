"""A k-nearest-neighbour index: every situation's features computed once, searched exactly.

``FeatureIndex.build(distance, situations)`` computes each situation's per-frame
features with a ``GroupedCostDistance`` (``ball`` or ``multi_agent``) and stores them all
in one float64 array, laid out the way the compiled kernels read candidates
((frames, features, situations)). The situations themselves are not kept, so the index
can be built from a generator far larger than memory would hold as ``Situation``s.

``search(query, k, exclude_match=...)`` is exact: it returns the same neighbours, with the
same distances and in the same order, as ``BruteForceRetriever`` on the corpus without
the query and the excluded match. It uses the distance's lower bound
(``distance_similarity_functions.lower_bounds``) to avoid scoring most of them:

1. Bound every stored situation from below (one pass over the stored features).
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

Threads: step 1, bounding every stored situation, is most of a query's time on a large
index; ``threads`` > 1 runs it on that many threads (``lower_bounds``), with identical
results. Steps 2-3 stay on one thread. The default, 1, suits callers that already run
in parallel processes.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.banded_dtw import CostTerm, grouped_cost_dtw
from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.lower_bounds import check_threads, grouped_cost_lower_bounds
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
    ) -> None:
        """Use ``build``; this takes features already laid out as (n, F, N)."""

        if features.ndim != 3 or features.shape[2] != len(keys) or features.dtype != np.float64:
            raise ValueError(f"expected float64 features (n, F, {len(keys)}), got {features.shape}")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate situation keys in the index")
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError(f"batch must be a positive integer, got {batch!r}")
        check_threads(threads)
        self.distance = distance
        self.threads = threads
        self.features = np.ascontiguousarray(features)
        self.keys: tuple[Key, ...] = tuple(keys)
        self.batch = batch
        self.terms: list[CostTerm] = distance.cost_terms(features.shape[1])
        self._row = {key: i for i, key in enumerate(self.keys)}
        matches = sorted({m for m, _ in self.keys})
        self._match_code = {m: i for i, m in enumerate(matches)}
        self._matches = np.array([self._match_code[m] for m, _ in self.keys], dtype=np.int64)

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
        block: list[NDArray[np.float64]] = []

        def flush() -> None:
            assert features is not None
            start = len(keys) - len(block)
            features[:, :, start : len(keys)] = np.stack(block, axis=-1)
            block.clear()

        for situation in items:
            values = np.asarray(distance.frame_features(situation), dtype=np.float64)
            if features is None:
                features = np.empty((*values.shape, count))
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
        return cls(distance, features, keys, batch, threads)

    def __len__(self) -> int:
        return len(self.keys)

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
        q, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return [], IndexSearchStats(0, 0, time.perf_counter() - start, 0.0)

        bounds = grouped_cost_lower_bounds(
            q, self.features, self.terms, self.distance.window, threads=self.threads
        )
        bounds = bounds[candidates]
        bounded = time.perf_counter()

        scored_rows: list[NDArray[np.int64]] = []
        scored_values: list[NDArray[np.float64]] = []
        first = min(len(candidates), 2 * k)  # enough for a tight first threshold
        nearest_bounds = np.argpartition(bounds, first - 1)[:first] if first < len(bounds) else None
        initial = np.arange(len(candidates)) if nearest_bounds is None else nearest_bounds
        self._score(q, candidates[initial], scored_rows, scored_values)
        threshold = _kth(scored_values, k)

        done = np.zeros(len(candidates), dtype=np.bool_)
        done[initial] = True
        remaining = np.flatnonzero(~done & (bounds <= threshold))
        remaining = remaining[np.argsort(bounds[remaining], kind="stable")]
        for begin in range(0, len(remaining), self.batch):
            chunk = remaining[begin : begin + self.batch]
            chunk = chunk[bounds[chunk] <= threshold]
            if len(chunk) == 0:
                break  # sorted by bound: nothing later can pass either
            self._score(q, candidates[chunk], scored_rows, scored_values)
            threshold = _kth(scored_values, k)

        rows = np.concatenate(scored_rows)
        hits = self._nearest(rows, np.concatenate(scored_values), k)
        stats = IndexSearchStats(
            candidates=len(candidates),
            scored=len(rows),
            bound_seconds=bounded - start,
            refine_seconds=time.perf_counter() - bounded,
        )
        return hits, stats

    def exhaustive_search(
        self, query: Situation, k: int, exclude_match: str | None = None
    ) -> list[IndexHit]:
        """``search`` without pruning: every candidate scored. The reference for checks."""

        check_k(k)
        q, candidates = self._query(query, exclude_match)
        if len(candidates) == 0:
            return []
        rows: list[NDArray[np.int64]] = []
        values: list[NDArray[np.float64]] = []
        self._score(q, candidates, rows, values)
        return self._nearest(np.concatenate(rows), np.concatenate(values), k)

    def _query(
        self, query: Situation, exclude_match: str | None
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """The query's features and the rows it is searched against."""

        q = np.asarray(self.distance.frame_features(query), dtype=np.float64)
        if q.shape != self.features.shape[:2]:
            raise ValueError(f"query features {q.shape}, index has {self.features.shape[:2]}")
        allowed = np.ones(len(self), dtype=np.bool_)
        if exclude_match is not None and exclude_match in self._match_code:
            allowed &= self._matches != self._match_code[exclude_match]
        own = self._row.get(situation_key(query))
        if own is not None:
            allowed[own] = False
        return q, np.flatnonzero(allowed)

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
        rows: NDArray[np.int64],
        scored_rows: list[NDArray[np.int64]],
        scored_values: list[NDArray[np.float64]],
    ) -> None:
        for begin in range(0, len(rows), self.batch):
            chunk = rows[begin : begin + self.batch]
            values = grouped_cost_dtw(
                q, self.features[:, :, chunk], self.terms, self.distance.window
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
