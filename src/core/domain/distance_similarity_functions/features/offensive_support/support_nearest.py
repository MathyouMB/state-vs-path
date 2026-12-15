"""The nearest teammate's distance to the ball carrier, in metres; NaN without a carrier."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import SHORT_PASS_M


class SupportNearest(Feature):
    """The nearest teammate's distance to the ball carrier, in metres; NaN without a carrier."""

    name = "support_nearest"
    scale = SHORT_PASS_M
    always_defined = False
    undefined_without_carrier = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return frames.at_carrier_frames(frames.teammate_distances[:, 0])
