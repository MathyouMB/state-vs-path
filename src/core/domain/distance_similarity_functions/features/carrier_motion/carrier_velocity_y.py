"""The velocity along y of the attacker nearest the ball, in m/s; NaN before the
velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class CarrierVelocityY(Feature):
    """The velocity along y of the attacker nearest the ball, in m/s; NaN before the
    velocity lag."""

    name = "carrier_velocity_y"
    scale = PLAYER_SPRINT_MS
    mirrored = True
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        velocity: NDArray[np.float64] = frames.attacker_velocities[
            np.arange(len(frames.ball)), frames.nearest_attacker, 1
        ]
        return velocity
