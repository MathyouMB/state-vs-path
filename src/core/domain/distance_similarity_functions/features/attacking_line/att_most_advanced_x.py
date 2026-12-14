"""The x of the attacker nearest the attacked goal, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class MostAdvancedAttackerX(Feature):
    """The x of the attacker nearest the attacked goal, in metres."""

    name = "att_most_advanced_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        most_advanced: NDArray[np.float64] = frames.attackers[..., 0].max(axis=1)
        return most_advanced
