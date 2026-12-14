"""The ball's velocity along y, in m/s; NaN before the velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import FIRM_PASS_MS


class BallVelocityY(Feature):
    """The ball's velocity along y, in m/s; NaN before the velocity lag."""

    name = "ball_velocity_y"
    scale = FIRM_PASS_MS
    mirrored = True
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.ball_velocity[:, 1]
