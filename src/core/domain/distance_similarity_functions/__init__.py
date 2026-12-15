"""The distances between situations, and their DTW engine."""

from .ball_dtw import BallDTWDistance, ball_spec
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
    ComposedDistance,
    DistanceSpec,
    Dtw,
    DtwDistance,
    EndState,
    FlaggedDtwDistance,
    FrameCost,
    FrameFlag,
    StateDistance,
    Tracking,
    WeightedGroup,
    distance_from_spec,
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
from .end_state import (
    MIN_FRAMES,
    STATE_FRAMES,
    VELOCITY_LAG_FRAMES,
    EndStateDistance,
    end_state_spec,
)
from .interaction import InteractionAwareDistance, InteractionWeights, interaction_spec
from .mirror import mirrored_situation, nearer, query_versions
from .multi_agent import MultiAgentDistance, multi_agent_spec
from .play2vec.model import Play2VecConfig, Play2VecFitter, precompute_features
from .spec_mapping import spec_from_mapping, spec_to_mapping

__all__ = [
    "CHUNKS_PER_THREAD",
    "DEFAULT_WINDOW_FRAMES",
    "MIN_FRAMES",
    "SAFETY_FACTOR",
    "STATE_FRAMES",
    "VELOCITY_LAG_FRAMES",
    "BallDTWDistance",
    "BatchDistanceFunction",
    "ComposedDistance",
    "CostTerm",
    "DistanceFunction",
    "DistanceSpec",
    "Dtw",
    "DtwDistance",
    "EndState",
    "EndStateDistance",
    "FlaggedDtwDistance",
    "FlaggedGroupedCostDistance",
    "FrameCost",
    "FrameFlag",
    "GroupedCostDistance",
    "InteractionAwareDistance",
    "InteractionWeights",
    "LowerBoundedDistance",
    "MissingBallObservationError",
    "MultiAgentDistance",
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
    "ball_spec",
    "blocked",
    "box_lower_bounds",
    "check_threads",
    "distance_from_spec",
    "empty_edges",
    "end_state_spec",
    "grouped_cost_dtw",
    "grouped_cost_lower_bounds",
    "grow_tables",
    "interaction_spec",
    "max_threads",
    "mirrored_situation",
    "multi_agent_spec",
    "nearer",
    "precompute_features",
    "query_envelope",
    "query_versions",
    "spec_from_mapping",
    "spec_to_mapping",
    "variable_weight_envelope",
    "variable_weight_lower_bounds",
]
