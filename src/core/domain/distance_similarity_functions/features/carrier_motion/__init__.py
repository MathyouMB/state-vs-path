"""How the attacker nearest the ball is moving."""

from distance_similarity_functions.features.base import FeatureGroup

from .carrier_speed import CarrierSpeed
from .carrier_velocity_x import CarrierVelocityX
from .carrier_velocity_y import CarrierVelocityY

CARRIER_MOTION = FeatureGroup(
    "carrier_motion",
    (
        CarrierVelocityX(),
        CarrierVelocityY(),
        CarrierSpeed(),
    ),
)
