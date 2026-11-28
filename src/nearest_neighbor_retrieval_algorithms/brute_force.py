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

Key = tuple[str, str]  # (match_id, situation id)


def situation_key(situation: Situation) -> Key:
    return (situation.match_id, situation.id)


def check_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_k(k: int) -> None:
    check_positive_integer("k", k)


def other_candidates(query: Situation, corpus: Sequence[Situation]) -> list[Situation]:
    """The corpus without the query, rejecting duplicate identities."""

    query_key = situation_key(query)
    seen: set[Key] = set()
    candidates: list[Situation] = []
    for candidate in corpus:
        key = situation_key(candidate)
        if key in seen:
            raise ValueError(f"duplicate situation in corpus: {key}")
        seen.add(key)
        if key != query_key:
            candidates.append(candidate)
    return candidates


def checked_distance(value: float, candidate: Situation) -> float:
    if not math.isfinite(value) or value < 0:
        key = situation_key(candidate)
        raise ValueError(f"distance to {key} is {value}; expected finite and >= 0")
    return value


def nearest(scored: Sequence[tuple[float, Key, Situation]], k: int) -> list[SearchResult]:
    """The k best (distance, key, situation) entries: ascending distance, ties by key."""

    ordered = sorted(scored, key=lambda item: (item[0], item[1]))
    return [SearchResult(situation=s, distance=d) for d, _, s in ordered[:k]]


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
            values = [float(v) for v in distance.distances_to(query, candidates)]
        else:
            values = [float(distance(query, c)) for c in candidates]
        scored = [
            (checked_distance(value, c), situation_key(c), c)
            for value, c in zip(values, candidates, strict=True)
        ]
        return nearest(scored, k)
