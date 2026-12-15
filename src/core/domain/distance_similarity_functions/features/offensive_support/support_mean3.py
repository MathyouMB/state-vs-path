"""The mean distance of the ball carrier's three nearest teammates, in metres; NaN
without a carrier."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import SHORT_PASS_M

SUPPORT_TEAMMATES = 3


class SupportMeanThree(Feature):
    """The mean distance of the ball carrier's three nearest teammates, in metres; NaN
    without a carrier."""

    name = "support_mean3"
    scale = SHORT_PASS_M
    always_defined = False
    undefined_without_carrier = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        nearest_three = frames.teammate_distances[:, :SUPPORT_TEAMMATES]
        return frames.at_carrier_frames(nearest_three.mean(axis=1))
