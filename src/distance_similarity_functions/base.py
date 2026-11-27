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
