"""The nearest defender's distance to the ball, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PRESSING_RANGE_M


class NearestDefenderDistance(Feature):
    """The nearest defender's distance to the ball, in metres."""

    name = "nearest_defender_distance"
    scale = PRESSING_RANGE_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest: NDArray[np.float64] = frames.defender_distances.min(axis=1)
        return nearest
