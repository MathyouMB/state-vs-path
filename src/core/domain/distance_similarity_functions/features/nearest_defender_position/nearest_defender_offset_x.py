"""How far the defender nearest the ball is beyond it along x, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PRESSING_RANGE_M


class NearestDefenderOffsetX(Feature):
    """How far the defender nearest the ball is beyond it along x, in metres."""

    name = "nearest_defender_offset_x"
    scale = PRESSING_RANGE_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest = frames.defenders[np.arange(len(frames.ball)), frames.nearest_defender]
        return nearest[:, 0] - frames.ball[:, 0]
