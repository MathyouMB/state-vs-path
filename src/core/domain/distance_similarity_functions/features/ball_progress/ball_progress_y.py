"""How far the ball has moved along y since the situation's first frame, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_WIDTH_M


class BallProgressY(Feature):
    """How far the ball has moved along y since the situation's first frame, in metres."""

    name = "ball_progress_y"
    scale = PITCH_WIDTH_M
    mirrored = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        progress: NDArray[np.float64] = frames.ball[:, 1] - frames.ball[0, 1]
        return progress
