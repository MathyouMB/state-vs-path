"""The distances between situations, and their DTW engine."""

from .ball_dtw import BallDTWDistance, MissingBallObservationError
from .base import (
    BatchDistanceFunction,
    DistanceFunction,
    FlaggedGroupedCostDistance,
    GroupedCostDistance,
    LowerBoundedDistance,
    StateTrajectoryDistance,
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
    CORPUS_SCALING,
    MIN_FRAMES,
    STATE_FRAMES,
    VELOCITY_LAG_FRAMES,
    EndStateDistance,
    EndStateScaling,
    fit_scaling,
)
from .end_state_dtw import (
    EndStateDTWDistance,
    EndStateHybridDistance,
    HybridWeighting,
    end_state_distances,
    raw_state_sequences,
)
from .interaction import InteractionAwareDistance, InteractionWeights
from .mirror import mirrored_situation, nearer, query_versions
from .multi_agent import MultiAgentDistance
from .play2vec.model import Play2VecConfig, Play2VecFitter, precompute_features

__all__ = [
    "CHUNKS_PER_THREAD",
    "CORPUS_SCALING",
    "MIN_FRAMES",
    "SAFETY_FACTOR",
    "STATE_FRAMES",
    "VELOCITY_LAG_FRAMES",
    "BallDTWDistance",
    "BatchDistanceFunction",
    "CostTerm",
    "DistanceFunction",
    "EndStateDTWDistance",
    "EndStateDistance",
    "EndStateHybridDistance",
    "EndStateScaling",
    "FlaggedGroupedCostDistance",
    "GroupedCostDistance",
    "HybridWeighting",
    "InteractionAwareDistance",
    "InteractionWeights",
    "LowerBoundedDistance",
    "MissingBallObservationError",
    "MultiAgentDistance",
    "Play2VecConfig",
    "Play2VecFitter",
    "StateTrajectoryDistance",
    "TableEdges",
    "VariableWeightEnvelope",
    "always_active_lower_bounds",
    "always_active_terms",
    "blocked",
    "box_lower_bounds",
    "check_threads",
    "empty_edges",
    "end_state_distances",
    "fit_scaling",
    "grouped_cost_dtw",
    "grouped_cost_lower_bounds",
    "grow_tables",
    "max_threads",
    "mirrored_situation",
    "nearer",
    "precompute_features",
    "query_envelope",
    "query_versions",
    "raw_state_sequences",
    "variable_weight_envelope",
    "variable_weight_lower_bounds",
]
