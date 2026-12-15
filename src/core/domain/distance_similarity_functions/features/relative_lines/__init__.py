"""Where the offside line is relative to the ball and the most advanced attacker."""

from distance_similarity_functions.features.base import FeatureGroup

from .most_advanced_beyond_offside_line import MostAdvancedBeyondOffsideLine
from .offside_line_to_ball import OffsideLineToBall

RELATIVE_LINES = FeatureGroup(
    "relative_lines",
    (
        OffsideLineToBall(),
        MostAdvancedBeyondOffsideLine(),
    ),
)
