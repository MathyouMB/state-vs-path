"""The experiments: accuracy protocol, classifier baseline and speed benchmark."""

from .benchmark.speed import (
    DEFAULT_SIZES,
    INDEX_KINDS,
    METHOD_NAMES,
    BenchmarkConfig,
    BenchmarkResult,
    GrowingUpdate,
    SizeResult,
    format_results,
    load_query_pool,
    run_benchmark,
)
from .classifiers import CLASSIFIERS
from .development_split import (
    DEVELOPMENT_MATCHES,
    EVALUATED_DATASETS,
    MATCH_SELECTIONS,
    TEST_MATCHES,
    MatchSelection,
    half_split,
    selected_matches,
)
from .methods import BRUTE, METHODS, RETRIEVERS
from .protocol import per_fold_rankings
from .report import BASE, Comparison, Scored, format_comparisons, format_table
from .run import (
    K_GRID,
    MAX_NEIGHBOURS,
    EvaluationConfig,
    EvaluationResult,
    TargetResult,
    evaluate,
    runs_required,
)
from .scoring import calibration_bins

__all__ = [
    "BASE",
    "BRUTE",
    "CLASSIFIERS",
    "DEFAULT_SIZES",
    "DEVELOPMENT_MATCHES",
    "EVALUATED_DATASETS",
    "INDEX_KINDS",
    "K_GRID",
    "MATCH_SELECTIONS",
    "MAX_NEIGHBOURS",
    "METHODS",
    "METHOD_NAMES",
    "RETRIEVERS",
    "TEST_MATCHES",
    "BenchmarkConfig",
    "BenchmarkResult",
    "Comparison",
    "EvaluationConfig",
    "EvaluationResult",
    "GrowingUpdate",
    "MatchSelection",
    "Scored",
    "SizeResult",
    "TargetResult",
    "calibration_bins",
    "evaluate",
    "format_comparisons",
    "format_results",
    "format_table",
    "half_split",
    "load_query_pool",
    "per_fold_rankings",
    "run_benchmark",
    "runs_required",
    "selected_matches",
]
