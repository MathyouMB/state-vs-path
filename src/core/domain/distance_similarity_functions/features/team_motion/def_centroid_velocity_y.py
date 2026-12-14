"""The defending centroid's velocity along y, in m/s; NaN before the velocity lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class DefendingCentroidVelocityY(Feature):
    """The defending centroid's velocity along y, in m/s; NaN before the velocity lag."""

    name = "def_centroid_velocity_y"
    scale = PLAYER_SPRINT_MS
    mirrored = True
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.defending_centroid_velocity[:, 1]
