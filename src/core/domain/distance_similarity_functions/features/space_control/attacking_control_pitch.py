"""The share of the pitch nearer an attacker than any defender."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames, control_cells
from distance_similarity_functions.features.scales import SHARE


class AttackingControlPitch(Feature):
    """The share of the pitch nearer an attacker than any defender."""

    name = "attacking_control_pitch"
    scale = SHARE

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.attacking_share(np.ones(len(control_cells()), dtype=np.bool_))
