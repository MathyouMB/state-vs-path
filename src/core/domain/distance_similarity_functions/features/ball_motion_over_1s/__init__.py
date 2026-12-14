"""How the ball has moved over the last second."""

from distance_similarity_functions.features.base import FeatureGroup

from .ball_velocity_1s_x import BallVelocityOver1sX
from .ball_velocity_1s_y import BallVelocityOver1sY

BALL_MOTION_OVER_1S = FeatureGroup(
    "ball_motion_over_1s",
    (
        BallVelocityOver1sX(),
        BallVelocityOver1sY(),
    ),
)
