"""The ball's distance to the attacked goal line along x, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import GOAL_X_M
from soccer_situation_domain import PITCH_LENGTH_M


class BylineDistance(Feature):
    """The ball's distance to the attacked goal line along x, in metres."""

    name = "byline_distance"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return GOAL_X_M - frames.ball[:, 0]
