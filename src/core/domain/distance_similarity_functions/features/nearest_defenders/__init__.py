"""How close the next defenders are to the ball."""

from distance_similarity_functions.features.base import FeatureGroup

from .nearest_three_defenders_distance import NearestThreeDefendersDistance
from .second_nearest_defender_distance import SecondNearestDefenderDistance
from .third_nearest_defender_distance import ThirdNearestDefenderDistance

NEAREST_DEFENDERS = FeatureGroup(
    "nearest_defenders",
    (
        SecondNearestDefenderDistance(),
        ThirdNearestDefenderDistance(),
        NearestThreeDefendersDistance(),
    ),
)
