"""How many players of either team are in the attacked penalty area."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.pitch_geometry import in_penalty_area
from distance_similarity_functions.features.scales import PLAYERS_ON_PITCH


class PlayersInBox(Feature):
    """How many players of either team are in the attacked penalty area."""

    name = "players_in_box"
    scale = PLAYERS_ON_PITCH

    def values(self, frames: Frames) -> NDArray[np.float64]:
        attackers = in_penalty_area(frames.attackers).sum(axis=1)
        defenders = in_penalty_area(frames.defenders).sum(axis=1)
        return (attackers + defenders).astype(np.float64)
