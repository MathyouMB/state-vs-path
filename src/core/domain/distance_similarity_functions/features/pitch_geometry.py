"""Where the goal the possessing team attacks, its penalty area and the touchlines are, in
canonical coordinates."""

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import GOAL_WIDTH_M, PITCH_LENGTH_M, PITCH_WIDTH_M

GOAL_X_M = PITCH_LENGTH_M / 2
GOAL_POST_Y_M = GOAL_WIDTH_M / 2
TOUCHLINE_Y_M = PITCH_WIDTH_M / 2
# The penalty area reaches 16.5 m into the pitch and 16.5 m to each side of the posts
# (Laws of the Game).
PENALTY_AREA_DEPTH_M = 16.5
PENALTY_AREA_HALF_WIDTH_M = GOAL_POST_Y_M + PENALTY_AREA_DEPTH_M


def in_penalty_area(points: NDArray[np.float64]) -> NDArray[np.bool_]:
    """(...,) whether each (..., 2) point is inside the attacked goal's penalty area."""

    inside: NDArray[np.bool_] = (points[..., 0] >= GOAL_X_M - PENALTY_AREA_DEPTH_M) & (
        np.abs(points[..., 1]) <= PENALTY_AREA_HALF_WIDTH_M
    )
    return inside
