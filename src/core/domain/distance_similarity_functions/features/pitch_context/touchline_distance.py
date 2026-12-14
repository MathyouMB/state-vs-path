"""The ball's distance to the nearer touchline, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import TOUCHLINE_Y_M
from soccer_situation_domain import PITCH_WIDTH_M


class TouchlineDistance(Feature):
    """The ball's distance to the nearer touchline, in metres."""

    name = "touchline_distance"
    scale = PITCH_WIDTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return TOUCHLINE_Y_M - np.abs(frames.ball[:, 1])
