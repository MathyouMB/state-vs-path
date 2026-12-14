"""How fast the nearest defender closes on the ball carrier."""

from distance_similarity_functions.features.base import FeatureGroup

from .closing_speed import ClosingSpeed

CLOSING_SPEED = FeatureGroup("closing_speed", (ClosingSpeed(),))
