"""Where the ball is."""

from distance_similarity_functions.features.base import FeatureGroup

from .ball_x import BallX
from .ball_y import BallY

BALL_POSITION = FeatureGroup(
    "ball_position",
    (
        BallX(),
        BallY(),
    ),
)
