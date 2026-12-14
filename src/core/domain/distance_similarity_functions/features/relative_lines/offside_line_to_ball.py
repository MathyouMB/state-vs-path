"""How far the offside line (second-last defender) is beyond the ball along x, in
metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class OffsideLineToBall(Feature):
    """How far the offside line (second-last defender) is beyond the ball along x, in
    metres."""

    name = "offside_line_to_ball"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.offside_line_x - frames.ball[:, 0]
