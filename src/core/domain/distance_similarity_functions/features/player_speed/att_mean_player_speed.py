"""The attackers' mean speed, in m/s; NaN before the velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class AttackingMeanPlayerSpeed(Feature):
    """The attackers' mean speed, in m/s; NaN before the velocity lag."""

    name = "att_mean_player_speed"
    scale = PLAYER_SPRINT_MS
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        speeds = np.linalg.norm(frames.attacker_velocities, axis=-1)
        mean: NDArray[np.float64] = speeds.mean(axis=1)
        return mean
