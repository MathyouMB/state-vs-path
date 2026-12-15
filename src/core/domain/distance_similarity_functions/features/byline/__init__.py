"""How far the ball is from the attacked goal line."""

from distance_similarity_functions.features.base import FeatureGroup

from .byline_distance import BylineDistance

BYLINE = FeatureGroup("byline", (BylineDistance(),))
