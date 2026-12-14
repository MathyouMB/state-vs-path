"""Where and how fast the ball was when the situation began."""

from distance_similarity_functions.features.base import FeatureGroup

from .start_ball_speed import StartBallSpeed
from .start_ball_x import StartBallX
from .start_ball_y import StartBallY
from .start_touchline_distance import StartTouchlineDistance

BALL_START = FeatureGroup(
    "ball_start",
    (
        StartBallX(),
        StartBallY(),
        StartBallSpeed(),
        StartTouchlineDistance(),
    ),
)
