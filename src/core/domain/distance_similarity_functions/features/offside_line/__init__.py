"""Where the offside line is."""

from distance_similarity_functions.features.base import FeatureGroup

from .offside_line_x import OffsideLineX

OFFSIDE_LINE = FeatureGroup("offside_line", (OffsideLineX(),))
