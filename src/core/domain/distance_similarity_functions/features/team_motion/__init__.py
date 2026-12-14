"""How each team's outfield players are moving as a whole."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_centroid_velocity_x import AttackingCentroidVelocityX
from .att_centroid_velocity_y import AttackingCentroidVelocityY
from .def_centroid_velocity_x import DefendingCentroidVelocityX
from .def_centroid_velocity_y import DefendingCentroidVelocityY

TEAM_MOTION = FeatureGroup(
    "team_motion",
    (
        AttackingCentroidVelocityX(),
        AttackingCentroidVelocityY(),
        DefendingCentroidVelocityX(),
        DefendingCentroidVelocityY(),
    ),
)
