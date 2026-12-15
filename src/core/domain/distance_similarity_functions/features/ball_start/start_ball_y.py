"""The ball's y in the situation's first frame, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_WIDTH_M


class StartBallY(Feature):
    """The ball's y in the situation's first frame, in metres."""

    name = "start_ball_y"
    scale = PITCH_WIDTH_M
    mirrored = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return np.full(len(frames.ball), frames.ball[0, 1])
