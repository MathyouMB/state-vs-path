"""The share of the attacked penalty area nearer an attacker than any defender."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames, control_cells
from distance_similarity_functions.features.pitch_geometry import in_penalty_area
from distance_similarity_functions.features.scales import SHARE


class AttackingControlBox(Feature):
    """The share of the attacked penalty area nearer an attacker than any defender."""

    name = "attacking_control_box"
    scale = SHARE

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.attacking_share(in_penalty_area(control_cells()))
