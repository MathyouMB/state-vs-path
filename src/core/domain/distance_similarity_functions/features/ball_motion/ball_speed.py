"""The ball's speed, in m/s; NaN before the velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import FIRM_PASS_MS


class BallSpeed(Feature):
    """The ball's speed, in m/s; NaN before the velocity lag."""

    name = "ball_speed"
    scale = FIRM_PASS_MS
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        speed: NDArray[np.float64] = np.linalg.norm(frames.ball_velocity, axis=1)
        return speed
