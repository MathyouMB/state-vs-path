"""How many players are near the attacked goal."""

from distance_similarity_functions.features.base import FeatureGroup

from .attackers_in_attacking_third import AttackersInAttackingThird
from .players_in_box import PlayersInBox

BOX_PRESENCE = FeatureGroup(
    "box_presence",
    (
        PlayersInBox(),
        AttackersInAttackingThird(),
    ),
)
