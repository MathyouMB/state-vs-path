"""Who is near the ball and who is between it and the goal."""

from distance_similarity_functions.features.base import FeatureGroup

from .attackers_ahead_of_ball import AttackersAheadOfBall
from .attackers_within_10m import AttackersWithin10m
from .defenders_goal_side import DefendersGoalSide
from .defenders_in_shooting_cone import DefendersInShootingCone
from .defenders_within_5m import DefendersWithin5m
from .defenders_within_10m import DefendersWithin10m
from .nearest_attacker_distance import NearestAttackerDistance
from .nearest_defender_distance import NearestDefenderDistance

AROUND_BALL_CONTEXT = FeatureGroup(
    "around_ball_context",
    (
        NearestDefenderDistance(),
        NearestAttackerDistance(),
        DefendersWithin5m(),
        DefendersWithin10m(),
        AttackersWithin10m(),
        DefendersGoalSide(),
        AttackersAheadOfBall(),
        DefendersInShootingCone(),
    ),
)
