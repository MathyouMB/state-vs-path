from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import Situation


class DistanceFunction(Protocol):
    def __call__(
        self,
        a: Situation,
        b: Situation,
    ) -> float: ...


@runtime_checkable
class BatchDistanceFunction(Protocol):
    """A distance that can also score one query against many candidates at once.

    ``distances_to(query, candidates)`` must equal ``[d(query, c) for c in candidates]``;
    retrievers use it, when present, purely for speed.
    """

    def __call__(self, a: Situation, b: Situation) -> float: ...

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...


@runtime_checkable
class LowerBoundedDistance(Protocol):
    """A batch distance that can also bound its distances from below, cheaply.

    ``lower_bounds_to(query, candidates)[i] <= distances_to(query, candidates)[i]`` for
    every candidate; a bound of -inf means "no information". Retrievers use it to skip
    candidates that cannot be among the nearest, without changing the result.
    """

    def __call__(self, a: Situation, b: Situation) -> float: ...

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...
