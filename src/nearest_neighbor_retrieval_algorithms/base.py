import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from distance_similarity_functions.base import DistanceFunction
from soccer_situation_domain.situation import Situation, SituationKey, situation_key


@dataclass(frozen=True)
class SearchResult:
    situation: Situation
    distance: float


class Retriever(Protocol):
    def search(
        self,
        query: Situation,
        corpus: Sequence[Situation],
        distance: DistanceFunction,
        k: int,
    ) -> list[SearchResult]: ...


def check_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_k(k: int) -> None:
    check_positive_integer("k", k)


def check_prefix_frames(frames: int, stored_frames: int) -> None:
    """Raise unless situations of ``stored_frames`` frames can be cut to their first ``frames``."""

    if isinstance(frames, bool) or not isinstance(frames, int):
        raise ValueError(f"frames must be an integer, got {frames!r}")
    if not 1 <= frames <= stored_frames:
        raise ValueError(f"frames must be in 1..{stored_frames}, got {frames}")


def other_candidates(query: Situation, corpus: Sequence[Situation]) -> list[Situation]:
    """The corpus without the query, rejecting duplicate identities."""

    query_key = situation_key(query)
    seen: set[SituationKey] = set()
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


def nearest(scored: Sequence[tuple[float, SituationKey, Situation]], k: int) -> list[SearchResult]:
    """The k best (distance, key, situation) entries: ascending distance, ties by key."""

    ordered = sorted(scored, key=lambda item: (item[0], item[1]))
    return [
        SearchResult(situation=situation, distance=distance)
        for distance, _, situation in ordered[:k]
    ]
