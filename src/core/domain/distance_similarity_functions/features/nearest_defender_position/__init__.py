"""Where the defender nearest the ball stands relative to it."""

from distance_similarity_functions.features.base import FeatureGroup

from .nearest_defender_offset_x import NearestDefenderOffsetX
from .nearest_defender_offset_y import NearestDefenderOffsetY

NEAREST_DEFENDER_POSITION = FeatureGroup(
    "nearest_defender_position",
    (
        NearestDefenderOffsetX(),
        NearestDefenderOffsetY(),
    ),
)
