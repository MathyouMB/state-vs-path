"""The defending outfield players' mean distance to their centroid, in metres."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import HALF_DIAGONAL_M


class DefendingCompactness(Feature):
    """The defending outfield players' mean distance to their centroid, in metres."""

    name = "def_compactness"
    scale = HALF_DIAGONAL_M

    def values(self, frames: Frames) -> NDArray[np.float64]:
        distances = np.linalg.norm(
            frames.defending_outfield - frames.defending_centroid[:, None], axis=-1
        )
        compactness: NDArray[np.float64] = distances.mean(axis=1)
        return compactness
