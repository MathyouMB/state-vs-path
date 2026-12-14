"""How many attackers are nearer the attacked goal line than the ball."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM


class AttackersAheadOfBall(Feature):
    """How many attackers are nearer the attacked goal line than the ball."""

    name = "attackers_ahead_of_ball"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return (frames.attackers[..., 0] > frames.ball[:, None, 0]).sum(axis=1).astype(np.float64)
