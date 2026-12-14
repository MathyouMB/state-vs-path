"""How much of the pitch the attacking team controls (its players' Voronoi cells)."""

from distance_similarity_functions.features.base import FeatureGroup

from .attacking_control_ahead_of_ball import AttackingControlAheadOfBall
from .attacking_control_box import AttackingControlBox
from .attacking_control_final_third import AttackingControlFinalThird
from .attacking_control_near_ball import AttackingControlNearBall
from .attacking_control_pitch import AttackingControlPitch

SPACE_CONTROL = FeatureGroup(
    "space_control",
    (
        AttackingControlPitch(),
        AttackingControlFinalThird(),
        AttackingControlBox(),
        AttackingControlNearBall(),
        AttackingControlAheadOfBall(),
    ),
)
