"""How many defenders are within 5 m of the ball."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM

RADIUS_M = 5.0


class DefendersWithin5m(Feature):
    """How many defenders are within 5 m of the ball."""

    name = "defenders_within_5m"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return (frames.defender_distances < RADIUS_M).sum(axis=1).astype(np.float64)
