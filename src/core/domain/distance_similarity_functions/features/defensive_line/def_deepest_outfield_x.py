"""The x of the defending outfield player nearest their own goal, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from soccer_situation_domain import PITCH_LENGTH_M


class DeepestDefenderX(Feature):
    """The x of the defending outfield player nearest their own goal, in metres."""

    name = "def_deepest_outfield_x"
    scale = PITCH_LENGTH_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        deepest: NDArray[np.float64] = frames.defending_outfield[..., 0].max(axis=1)
        return deepest
