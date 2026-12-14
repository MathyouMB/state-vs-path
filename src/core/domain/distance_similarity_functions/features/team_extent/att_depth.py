"""The spread of the attacking outfield players' x, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class AttackingDepth(Feature):
    """The spread of the attacking outfield players' x, in metres."""

    name = "att_depth"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return np.ptp(frames.attacking_outfield[..., 0], axis=1)
