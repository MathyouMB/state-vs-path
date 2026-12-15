"""How many attackers within 25 m of the ball have an open line from it."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM

SHORT_LANE_M = 25.0


class OpenShortPassingLanes(Feature):
    """How many attackers within 25 m of the ball have an open line from it."""

    name = "open_short_passing_lanes"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        open_lanes, lengths = frames.passing_lanes
        return (open_lanes & (lengths < SHORT_LANE_M)).sum(axis=1).astype(np.float64)
