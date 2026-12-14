"""The x of the second-last defender, keeper included, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class OffsideLineX(Feature):
    """The x of the second-last defender, keeper included, in metres."""

    name = "offside_line_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.offside_line_x
