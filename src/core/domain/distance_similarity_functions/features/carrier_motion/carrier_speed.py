"""The speed of the attacker nearest the ball, in m/s; NaN before the velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class CarrierSpeed(Feature):
    """The speed of the attacker nearest the ball, in m/s; NaN before the velocity lag."""

    name = "carrier_speed"
    scale = PLAYER_SPRINT_MS
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        velocity = frames.attacker_velocities[np.arange(len(frames.ball)), frames.nearest_attacker]
        speed: NDArray[np.float64] = np.linalg.norm(velocity, axis=1)
        return speed
