"""How wide and deep each team's outfield players spread."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_depth import AttackingDepth
from .att_width import AttackingWidth
from .def_depth import DefendingDepth
from .def_width import DefendingWidth

TEAM_EXTENT = FeatureGroup(
    "team_extent",
    (
        AttackingWidth(),
        DefendingWidth(),
        AttackingDepth(),
        DefendingDepth(),
    ),
)
