"""The spread of the attacking outfield players' y, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_WIDTH_M


class AttackingWidth(Feature):
    """The spread of the attacking outfield players' y, in metres."""

    name = "att_width"
    scale = PITCH_WIDTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return np.ptp(frames.attacking_outfield[..., 1], axis=1)
