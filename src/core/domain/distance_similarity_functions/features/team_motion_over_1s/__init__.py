"""How each team's outfield players have moved as a whole over the last second."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_centroid_velocity_1s_x import AttackingCentroidVelocityOver1sX
from .att_centroid_velocity_1s_y import AttackingCentroidVelocityOver1sY
from .def_centroid_velocity_1s_x import DefendingCentroidVelocityOver1sX
from .def_centroid_velocity_1s_y import DefendingCentroidVelocityOver1sY

TEAM_MOTION_OVER_1S = FeatureGroup(
    "team_motion_over_1s",
    (
        AttackingCentroidVelocityOver1sX(),
        AttackingCentroidVelocityOver1sY(),
        DefendingCentroidVelocityOver1sX(),
        DefendingCentroidVelocityOver1sY(),
    ),
)
