"""How far the defender nearest the ball is from it along y, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PRESSING_RANGE_M


class NearestDefenderOffsetY(Feature):
    """How far the defender nearest the ball is from it along y, in metres."""

    name = "nearest_defender_offset_y"
    scale = PRESSING_RANGE_M
    mirrored = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest = frames.defenders[np.arange(len(frames.ball)), frames.nearest_defender]
        return nearest[:, 1] - frames.ball[:, 1]
