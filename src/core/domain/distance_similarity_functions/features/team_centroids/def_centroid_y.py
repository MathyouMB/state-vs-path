"""The y of the defending outfield players' mean position, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_WIDTH_M


class DefendingCentroidY(Feature):
    """The y of the defending outfield players' mean position, in metres."""

    name = "def_centroid_y"
    scale = PITCH_WIDTH_M
    mirrored = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.defending_centroid[:, 1]
