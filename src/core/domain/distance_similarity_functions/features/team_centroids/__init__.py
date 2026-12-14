"""Where each team's outfield players are on average."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_centroid_x import AttackingCentroidX
from .att_centroid_y import AttackingCentroidY
from .def_centroid_x import DefendingCentroidX
from .def_centroid_y import DefendingCentroidY

TEAM_CENTROIDS = FeatureGroup(
    "team_centroids",
    (
        AttackingCentroidX(),
        AttackingCentroidY(),
        DefendingCentroidX(),
        DefendingCentroidY(),
    ),
)
