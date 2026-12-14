"""How near the ball carrier's teammates are."""

from distance_similarity_functions.features.base import FeatureGroup

from .support_mean3 import SupportMeanThree
from .support_nearest import SupportNearest

OFFENSIVE_SUPPORT = FeatureGroup(
    "offensive_support",
    (
        SupportNearest(),
        SupportMeanThree(),
    ),
)
