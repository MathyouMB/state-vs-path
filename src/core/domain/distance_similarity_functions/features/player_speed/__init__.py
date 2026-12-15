"""How fast each team's players are moving."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_mean_player_speed import AttackingMeanPlayerSpeed
from .def_mean_player_speed import DefendingMeanPlayerSpeed

PLAYER_SPEED = FeatureGroup(
    "player_speed",
    (
        AttackingMeanPlayerSpeed(),
        DefendingMeanPlayerSpeed(),
    ),
)
