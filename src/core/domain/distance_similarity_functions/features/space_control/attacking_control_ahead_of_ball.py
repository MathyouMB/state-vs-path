"""The share of the pitch nearer the attacked goal line than the ball that is nearer
an attacker than any defender."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames, control_cells
from distance_similarity_functions.features.scales import SHARE


class AttackingControlAheadOfBall(Feature):
    """The share of the pitch nearer the attacked goal line than the ball that is nearer
    an attacker than any defender, undefined when no cell lies ahead of the ball."""

    name = "attacking_control_ahead_of_ball"
    scale = SHARE
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        ahead = control_cells()[None, :, 0] > frames.ball[:, None, 0]
        return frames.attacking_share(ahead)
