"""How many attackers nearer the attacked goal line than the ball have an open line
from it."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYERS_PER_TEAM


class OpenForwardPassingLanes(Feature):
    """How many attackers nearer the attacked goal line than the ball have an open line
    from it."""

    name = "open_forward_passing_lanes"
    scale = PLAYERS_PER_TEAM

    def values(self, frames: Frames) -> NDArray[np.float64]:
        open_lanes, _ = frames.passing_lanes
        forward = frames.attackers[..., 0] > frames.ball[:, None, 0]
        return (open_lanes & forward).sum(axis=1).astype(np.float64)
