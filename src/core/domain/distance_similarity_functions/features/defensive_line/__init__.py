"""How high the defending team's last outfield player stands."""

from distance_similarity_functions.features.base import FeatureGroup

from .def_deepest_outfield_x import DeepestDefenderX

DEFENSIVE_LINE = FeatureGroup("defensive_line", (DeepestDefenderX(),))
