"""Which teammates the ball could be passed to without a defender in the way."""

from distance_similarity_functions.features.base import FeatureGroup

from .open_forward_passing_lanes import OpenForwardPassingLanes
from .open_passing_lanes import OpenPassingLanes
from .open_short_passing_lanes import OpenShortPassingLanes

PASSING_LANES = FeatureGroup(
    "passing_lanes",
    (
        OpenPassingLanes(),
        OpenForwardPassingLanes(),
        OpenShortPassingLanes(),
    ),
)
