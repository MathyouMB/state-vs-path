"""Filter-and-refine k-nearest-neighbour search: exact results, fewer exact distances.

``CascadeRetriever`` returns exactly what ``BruteForceRetriever`` returns (same
neighbours, same distances, same order, same errors for the candidates it scores), but
skips candidates that provably cannot be among the k nearest:

1. Bound every candidate from below with the distance's ``lower_bounds_to``
   (``distance_similarity_functions.base.LowerBoundedDistance``), which is much cheaper
   than the distance itself.
2. Score candidates exactly, in batches, in increasing order of their bound (ties by
   (match_id, id)).
3. Stop once k candidates are scored and the next bound is larger than the k-th
   smallest distance so far. Every candidate left has a distance at least its bound, so
   it is strictly farther than the k-th neighbour and could not enter the result, even
   on a tie (ties are broken by key, and a candidate with an equal bound is still
   scored).

A distance without ``lower_bounds_to`` is searched by brute force, so the retriever
works with every method. ``search_with_stats`` also says how many candidates were
scored exactly, which is how well the bound prunes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from distance_similarity_functions.base import DistanceFunction, LowerBoundedDistance
from soccer_situation_domain.situation import Situation

from .base import SearchResult
from .brute_force import (
    BruteForceRetriever,
    check_k,
    checked_distance,
    nearest,
    other_candidates,
    situation_key,
)

# Candidates scored exactly per batch (the batched distance kernels work best on a few
# hundred at a time). Larger batches score a few more candidates than strictly needed.
DEFAULT_BATCH = 256


@dataclass(frozen=True)
class SearchStats:
    candidates: int  # candidates searched (the corpus without the query)
    scored: int  # candidates whose exact distance was computed

    @property
    def pruned_fraction(self) -> float:
        return 0.0 if self.candidates == 0 else 1.0 - self.scored / self.candidates


@dataclass(frozen=True)
class CascadeRetriever:
    """Retriever: lower bounds first, exact distances only where they could matter."""

    batch: int = DEFAULT_BATCH

    def __post_init__(self) -> None:
        if isinstance(self.batch, bool) or not isinstance(self.batch, int) or self.batch < 1:
            raise ValueError(f"batch must be a positive integer, got {self.batch!r}")

    def search(
        self,
        query: Situation,
        corpus: Sequence[Situation],
        distance: DistanceFunction,
        k: int,
    ) -> list[SearchResult]:
        return self.search_with_stats(query, corpus, distance, k)[0]

    def search_with_stats(
        self,
        query: Situation,
        corpus: Sequence[Situation],
        distance: DistanceFunction,
        k: int,
    ) -> tuple[list[SearchResult], SearchStats]:
        check_k(k)
        if not isinstance(distance, LowerBoundedDistance):
            candidates = other_candidates(query, corpus)
            results = BruteForceRetriever().search(query, corpus, distance, k)
            return results, SearchStats(len(candidates), len(candidates))

        candidates = other_candidates(query, corpus)
        if not candidates:
            return [], SearchStats(0, 0)
        bounds = np.asarray(distance.lower_bounds_to(query, candidates), dtype=np.float64)
        if bounds.shape != (len(candidates),) or np.isnan(bounds).any():
            raise ValueError("lower_bounds_to must return one non-NaN bound per candidate")
        keys = [situation_key(c) for c in candidates]
        order = sorted(range(len(candidates)), key=lambda i: (bounds[i], keys[i]))

        scored: list[tuple[float, tuple[str, str], Situation]] = []
        position = 0
        while position < len(order):
            if len(scored) >= k and bounds[order[position]] > _kth_distance(scored, k):
                break
            batch = [candidates[i] for i in order[position : position + self.batch]]
            values = distance.distances_to(query, batch)
            scored.extend(
                (checked_distance(float(v), c), situation_key(c), c)
                for v, c in zip(values, batch, strict=True)
            )
            position += len(batch)
        return nearest(scored, k), SearchStats(len(candidates), len(scored))


def _kth_distance(scored: Sequence[tuple[float, tuple[str, str], Situation]], k: int) -> float:
    return float(np.partition(np.array([d for d, _, _ in scored]), k - 1)[k - 1])
