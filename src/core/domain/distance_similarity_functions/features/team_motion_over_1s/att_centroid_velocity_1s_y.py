"""The attacking centroid's velocity along y over the last second, in m/s; NaN in
the first second."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class AttackingCentroidVelocityOver1sY(Feature):
    """The attacking centroid's velocity along y over the last second, in m/s; NaN in
    the first second."""

    name = "att_centroid_velocity_1s_y"
    scale = PLAYER_SPRINT_MS
    mirrored = True
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.attacking_centroid_velocity_over_1s[:, 1]
