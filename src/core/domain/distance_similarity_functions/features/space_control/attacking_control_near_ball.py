"""The share of the pitch within 15 m of the ball nearer an attacker than any
defender."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames, control_cells
from distance_similarity_functions.features.scales import SHARE

NEAR_BALL_M = 15.0


class AttackingControlNearBall(Feature):
    """The share of the pitch within 15 m of the ball nearer an attacker than any
    defender."""

    name = "attacking_control_near_ball"
    scale = SHARE

    def values(self, frames: Frames) -> NDArray[np.float64]:
        cells = control_cells()
        near_ball = ((cells[None] - frames.ball[:, None]) ** 2).sum(axis=-1) <= NEAR_BALL_M**2
        return frames.attacking_share(near_ball)
