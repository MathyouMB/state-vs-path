"""The distances between situations, and their DTW engine."""

from .base import (
    BatchDistanceFunction,
    DistanceFunction,
    FlaggedGroupedCostDistance,
    GroupedCostDistance,
    LowerBoundedDistance,
    StateTrajectoryDistance,
)
from .checks import DEFAULT_WINDOW_FRAMES, MissingBallObservationError
from .composed import (
    STATE_FRAMES,
    ComposedDistance,
    DistanceSpec,
    Dtw,
    DtwDistance,
    EndState,
    FeatureTable,
    FlaggedDtwDistance,
    FrameCost,
    FrameFlag,
    StateDistance,
    Tracking,
    WeightedGroup,
    distance_from_spec,
    feature_table,
    spec_with,
)
from .dtw.banded import CostTerm, grouped_cost_dtw
from .dtw.growing import TableEdges, empty_edges, grow_tables
from .dtw.lower_bounds import (
    SAFETY_FACTOR,
    blocked,
    box_lower_bounds,
    grouped_cost_lower_bounds,
    query_envelope,
)
from .dtw.threads import CHUNKS_PER_THREAD, check_threads, max_threads
from .dtw.weighted_mean_bounds import (
    VariableWeightEnvelope,
    always_active_lower_bounds,
    always_active_terms,
    variable_weight_envelope,
    variable_weight_lower_bounds,
)
from .features import FEATURE_GROUPS, FeatureGroup
from .fitting import fit_state_scales
from .mirror import mirrored_situation, nearer, query_versions
from .named_configs import NAMED_CONFIGS
from .named_specs import NAMED_SPECS, named_distance
from .play2vec.model import Play2VecConfig, Play2VecFitter, precompute_features
from .spec_mapping import spec_from_mapping, spec_to_mapping

__all__ = [
    "CHUNKS_PER_THREAD",
    "DEFAULT_WINDOW_FRAMES",
    "FEATURE_GROUPS",
    "NAMED_CONFIGS",
    "NAMED_SPECS",
    "SAFETY_FACTOR",
    "STATE_FRAMES",
    "BatchDistanceFunction",
    "ComposedDistance",
    "CostTerm",
    "DistanceFunction",
    "DistanceSpec",
    "Dtw",
    "DtwDistance",
    "EndState",
    "FeatureGroup",
    "FeatureTable",
    "FlaggedDtwDistance",
    "FlaggedGroupedCostDistance",
    "FrameCost",
    "FrameFlag",
    "GroupedCostDistance",
    "LowerBoundedDistance",
    "MissingBallObservationError",
    "Play2VecConfig",
    "Play2VecFitter",
    "StateDistance",
    "StateTrajectoryDistance",
    "TableEdges",
    "Tracking",
    "VariableWeightEnvelope",
    "WeightedGroup",
    "always_active_lower_bounds",
    "always_active_terms",
    "blocked",
    "box_lower_bounds",
    "check_threads",
    "distance_from_spec",
    "empty_edges",
    "feature_table",
    "fit_state_scales",
    "grouped_cost_dtw",
    "grouped_cost_lower_bounds",
    "grow_tables",
    "max_threads",
    "mirrored_situation",
    "named_distance",
    "nearer",
    "precompute_features",
    "query_envelope",
    "query_versions",
    "spec_from_mapping",
    "spec_to_mapping",
    "spec_with",
    "variable_weight_envelope",
    "variable_weight_lower_bounds",
]
