"""The largest x the ball has reached since the situation began, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class BallFurthestX(Feature):
    """The largest x the ball has reached since the situation began, in metres."""

    name = "ball_furthest_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        furthest: NDArray[np.float64] = np.maximum.accumulate(frames.ball[:, 0])
        return furthest
