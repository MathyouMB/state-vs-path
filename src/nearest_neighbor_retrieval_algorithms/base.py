from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from distance_similarity_functions.base import DistanceFunction
from soccer_situation_domain.situation import Situation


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
