"""Exhaustive k-nearest-neighbour search: score the query against every candidate.

Behaviour:
- Identity is (match_id, situation id). The query is excluded from its own results,
  and duplicate identities in the corpus are rejected as ambiguous.
- Results are ordered by ascending distance; ties are broken by (match_id, id),
  so the ordering is deterministic and independent of corpus order.
- An empty corpus (or one containing only the query) returns [].
- k must be a positive integer; if fewer than k candidates exist, all are returned.
- If the distance offers ``distances_to`` (BatchDistanceFunction), all candidates are
  scored in one batched call; the values, and so the results, are the same.
- A non-finite or negative distance raises ValueError naming the candidate.
  Errors raised by the distance function itself (e.g. missing observations)
  propagate unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

from distance_similarity_functions.base import BatchDistanceFunction, DistanceFunction
from soccer_situation_domain.situation import Situation, situation_key

from .base import SearchResult, check_k, checked_distance, nearest, other_candidates


class BruteForceRetriever:
    """Retriever: computes the distance to every candidate and keeps the k smallest."""

    def search(
        self,
        query: Situation,
        corpus: Sequence[Situation],
        distance: DistanceFunction,
        k: int,
    ) -> list[SearchResult]:
        check_k(k)
        candidates = other_candidates(query, corpus)
        if isinstance(distance, BatchDistanceFunction):
            values = [float(value) for value in distance.distances_to(query, candidates)]
        else:
            values = [float(distance(query, candidate)) for candidate in candidates]
        scored = [
            (checked_distance(value, candidate), situation_key(candidate), candidate)
            for value, candidate in zip(values, candidates, strict=True)
        ]
        return nearest(scored, k)
