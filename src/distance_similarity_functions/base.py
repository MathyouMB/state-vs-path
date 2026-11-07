from typing import Protocol

from soccer_situation_domain.situation import Situation


class DistanceFunction(Protocol):
    def __call__(
        self,
        a: Situation,
        b: Situation,
    ) -> float: ...
