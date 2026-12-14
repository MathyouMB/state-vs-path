"""How tightly each team's outfield players are packed."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_compactness import AttackingCompactness
from .def_compactness import DefendingCompactness

TEAM_COMPACTNESS = FeatureGroup(
    "team_compactness",
    (
        AttackingCompactness(),
        DefendingCompactness(),
    ),
)
