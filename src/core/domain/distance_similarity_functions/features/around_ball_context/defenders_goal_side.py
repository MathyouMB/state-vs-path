"""How many defenders are nearer the attacked goal line than the ball."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM


class DefendersGoalSide(Feature):
    """How many defenders are nearer the attacked goal line than the ball."""

    name = "defenders_goal_side"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return (frames.defenders[..., 0] > frames.ball[:, None, 0]).sum(axis=1).astype(np.float64)
