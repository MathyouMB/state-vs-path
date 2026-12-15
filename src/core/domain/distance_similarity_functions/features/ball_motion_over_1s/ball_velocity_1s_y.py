"""The ball's velocity along y over the last second, in m/s; NaN in the first second."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import FIRM_PASS_MS


class BallVelocityOver1sY(Feature):
    """The ball's velocity along y over the last second, in m/s; NaN in the first second."""

    name = "ball_velocity_1s_y"
    scale = FIRM_PASS_MS
    mirrored = True
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.ball_velocity_over_1s[:, 1]
