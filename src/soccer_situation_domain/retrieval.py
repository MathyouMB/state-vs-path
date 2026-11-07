from dataclasses import dataclass
from typing import Protocol, Sequence

from .situation import Situation


class DistanceFunction(Protocol):
    def __call__(
        self,
        a: Situation,
        b: Situation,
    ) -> float: ...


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