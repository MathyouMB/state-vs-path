"""How far forward the attacking team reaches."""

from distance_similarity_functions.features.base import FeatureGroup

from .att_most_advanced_x import MostAdvancedAttackerX

ATTACKING_LINE = FeatureGroup("attacking_line", (MostAdvancedAttackerX(),))
