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

import math
from collections.abc import Sequence

from distance_similarity_functions.base import BatchDistanceFunction, DistanceFunction
from soccer_situation_domain.situation import Situation

from .base import SearchResult


def situation_key(situation: Situation) -> tuple[str, str]:
    return (situation.match_id, situation.id)


class BruteForceRetriever:
    """Retriever: computes the distance to every candidate and keeps the k smallest."""

    def search(
        self,
        query: Situation,
        corpus: Sequence[Situation],
        distance: DistanceFunction,
        k: int,
    ) -> list[SearchResult]:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")

        query_key = situation_key(query)
        seen: set[tuple[str, str]] = set()
        candidates: list[Situation] = []
        for candidate in corpus:
            key = situation_key(candidate)
            if key in seen:
                raise ValueError(f"duplicate situation in corpus: {key}")
            seen.add(key)
            if key != query_key:
                candidates.append(candidate)

        if isinstance(distance, BatchDistanceFunction):
            values = [float(v) for v in distance.distances_to(query, candidates)]
        else:
            values = [float(distance(query, c)) for c in candidates]

        scored: list[tuple[float, tuple[str, str], Situation]] = []
        for value, candidate in zip(values, candidates, strict=True):
            key = situation_key(candidate)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"distance to {key} is {value}; expected finite and >= 0")
            scored.append((value, key, candidate))

        scored.sort(key=lambda item: (item[0], item[1]))
        return [SearchResult(situation=s, distance=d) for d, _, s in scored[:k]]
