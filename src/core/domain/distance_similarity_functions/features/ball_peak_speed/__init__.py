"""The fastest the ball has moved."""

from distance_similarity_functions.features.base import FeatureGroup

from .ball_peak_speed_1s import BallPeakSpeedOver1s
from .ball_peak_speed_so_far import BallPeakSpeedSoFar

BALL_PEAK_SPEED = FeatureGroup(
    "ball_peak_speed",
    (
        BallPeakSpeedOver1s(),
        BallPeakSpeedSoFar(),
    ),
)
