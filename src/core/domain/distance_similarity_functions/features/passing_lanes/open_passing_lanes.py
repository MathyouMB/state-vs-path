"""How many attackers have an open line from the ball (no defender within 2 m)."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM


class OpenPassingLanes(Feature):
    """How many attackers have an open line from the ball (no defender within 2 m)."""

    name = "open_passing_lanes"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        open_lanes, _ = frames.passing_lanes
        return open_lanes.sum(axis=1).astype(np.float64)
