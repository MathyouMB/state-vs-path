"""How many defenders are inside the angle between the goalposts, seen from the ball."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import GOAL_POST_Y_M, GOAL_X_M
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM


def in_shooting_cone(players: NDArray[np.float64], ball: NDArray[np.float64]) -> NDArray[np.bool_]:
    """(T, P) whether each player is inside the angle between the goalposts, seen from the ball."""

    to_player = players - ball[:, None]
    to_left_post = (np.array([GOAL_X_M, GOAL_POST_Y_M]) - ball)[:, None]
    to_right_post = (np.array([GOAL_X_M, -GOAL_POST_Y_M]) - ball)[:, None]

    right_of_left_post = (
        to_left_post[..., 0] * to_player[..., 1] - to_left_post[..., 1] * to_player[..., 0]
    )
    left_of_right_post = (
        to_player[..., 0] * to_right_post[..., 1] - to_player[..., 1] * to_right_post[..., 0]
    )

    inside: NDArray[np.bool_] = (right_of_left_post <= 0) & (left_of_right_post <= 0)
    return inside


class DefendersInShootingCone(Feature):
    """How many defenders are inside the angle between the goalposts, seen from the ball."""

    name = "defenders_in_shooting_cone"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        return in_shooting_cone(frames.defenders, frames.ball).sum(axis=1).astype(np.float64)
