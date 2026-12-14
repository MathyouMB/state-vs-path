"""How closely the ball carrier is pressed."""

from distance_similarity_functions.features.base import FeatureGroup

from .pressure import Pressure

DEFENSIVE_PRESSURE = FeatureGroup("defensive_pressure", (Pressure(),))
