"""Where the ball is relative to the goal and the touchlines."""

from distance_similarity_functions.features.base import FeatureGroup

from .goal_angle import GoalAngle
from .goal_distance import GoalDistance
from .touchline_distance import TouchlineDistance

PITCH_CONTEXT = FeatureGroup(
    "pitch_context",
    (
        GoalDistance(),
        GoalAngle(),
        TouchlineDistance(),
    ),
)
