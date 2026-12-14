"""The ball's x, in metres (the attacked goal is at +x)."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class BallX(Feature):
    """The ball's x, in metres (the attacked goal is at +x)."""

    name = "ball_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.ball[:, 0]
