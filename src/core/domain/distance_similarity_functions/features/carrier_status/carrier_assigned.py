"""1 in a frame with a ball carrier, 0 without."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import SHARE


class CarrierAssigned(Feature):
    """1 in a frame with a ball carrier, 0 without."""

    name = "carrier_assigned"
    scale = SHARE

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return (frames.carrier >= 0).astype(np.float64)
