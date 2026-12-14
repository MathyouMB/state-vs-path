"""The angle between the ball-to-goal line and the pitch's long axis, in radians
(0 = straight on)."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import GOAL_X_M
from distance_similarity_functions.features.scales import GOAL_ANGLE_RANGE_RAD


class GoalAngle(Feature):
    """The angle between the ball-to-goal line and the pitch's long axis, in radians
    (0 = straight on)."""

    name = "goal_angle"
    scale = GOAL_ANGLE_RANGE_RAD

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return np.abs(np.arctan2(frames.ball[:, 1], GOAL_X_M - frames.ball[:, 0]))
