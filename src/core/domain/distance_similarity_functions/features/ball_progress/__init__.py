"""How far the ball has travelled since the situation began."""

from distance_similarity_functions.features.base import FeatureGroup

from .ball_furthest_x import BallFurthestX
from .ball_progress_x import BallProgressX
from .ball_progress_y import BallProgressY

BALL_PROGRESS = FeatureGroup(
    "ball_progress",
    (
        BallProgressX(),
        BallProgressY(),
        BallFurthestX(),
    ),
)
