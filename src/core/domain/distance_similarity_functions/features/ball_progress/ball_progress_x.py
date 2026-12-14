"""How far the ball has moved along x since the situation's first frame, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class BallProgressX(Feature):
    """How far the ball has moved along x since the situation's first frame, in metres."""

    name = "ball_progress_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        progress: NDArray[np.float64] = frames.ball[:, 0] - frames.ball[0, 0]
        return progress
