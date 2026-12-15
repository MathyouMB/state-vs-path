"""How far the most advanced attacker is beyond the offside line along x, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class MostAdvancedBeyondOffsideLine(Feature):
    """How far the most advanced attacker is beyond the offside line along x, in metres."""

    name = "most_advanced_beyond_offside_line"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.attackers[..., 0].max(axis=1) - frames.offside_line_x
