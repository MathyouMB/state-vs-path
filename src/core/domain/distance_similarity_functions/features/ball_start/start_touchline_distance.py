"""The ball's distance to the nearer touchline in the situation's first frame, in
metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import TOUCHLINE_Y_M
from soccer_situation_domain import PITCH_WIDTH_M


class StartTouchlineDistance(Feature):
    """The ball's distance to the nearer touchline in the situation's first frame, in
    metres."""

    name = "start_touchline_distance"
    scale = PITCH_WIDTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return np.full(len(frames.ball), TOUCHLINE_Y_M - abs(frames.ball[0, 1]))
