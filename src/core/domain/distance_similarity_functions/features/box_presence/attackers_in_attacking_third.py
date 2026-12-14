"""How many attackers are in the attacking third."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM
from soccer_situation_domain import FINAL_THIRD_X_M


class AttackersInAttackingThird(Feature):
    """How many attackers are in the attacking third."""

    name = "attackers_in_attacking_third"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return (frames.attackers[..., 0] >= FINAL_THIRD_X_M).sum(axis=1).astype(np.float64)
