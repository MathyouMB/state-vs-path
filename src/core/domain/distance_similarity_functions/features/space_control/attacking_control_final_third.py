"""The share of the attacking third nearer an attacker than any defender."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames, control_cells
from distance_similarity_functions.features.scales import SHARE
from soccer_situation_domain import FINAL_THIRD_X_M


class AttackingControlFinalThird(Feature):
    """The share of the attacking third nearer an attacker than any defender."""

    name = "attacking_control_final_third"
    scale = SHARE

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.attacking_share(control_cells()[:, 0] >= FINAL_THIRD_X_M)
