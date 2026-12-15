"""The nearest defender's distance to the ball carrier, in metres; NaN without a carrier."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PRESSING_RANGE_M


class Pressure(Feature):
    """The nearest defender's distance to the ball carrier, in metres; NaN without a carrier."""

    name = "pressure"
    scale = PRESSING_RANGE_M
    always_defined = False
    undefined_without_carrier = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest = frames.opponent_distances[
            np.arange(len(frames.carrier_frames)), frames.nearest_opponent
        ]
        return frames.at_carrier_frames(nearest)
