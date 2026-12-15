"""The mean distance of the three defenders nearest the ball, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PRESSING_RANGE_M


class NearestThreeDefendersDistance(Feature):
    """The mean distance of the three defenders nearest the ball, in metres."""

    name = "nearest_three_defenders_distance"
    scale = PRESSING_RANGE_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest_three: NDArray[np.float64] = frames.sorted_defender_distances[:, :3].mean(axis=1)
        return nearest_three
