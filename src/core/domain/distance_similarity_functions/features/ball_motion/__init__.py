"""How the ball is moving."""

from distance_similarity_functions.features.base import FeatureGroup

from .ball_speed import BallSpeed
from .ball_velocity_x import BallVelocityX
from .ball_velocity_y import BallVelocityY

BALL_MOTION = FeatureGroup(
    "ball_motion",
    (
        BallVelocityX(),
        BallVelocityY(),
        BallSpeed(),
    ),
)
