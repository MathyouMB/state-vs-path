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
    "INDEX_KINDS",
    "K_GRID",
    "MAX_NEIGHBOURS",
    "METHODS",
    "METHOD_NAMES",
    "RETRIEVERS",
    "BenchmarkConfig",
    "BenchmarkResult",
    "Comparison",
    "EvaluationConfig",
    "EvaluationResult",
    "GrowingUpdate",
    "Scored",
    "SizeResult",
    "TargetResult",
    "calibration_bins",
    "evaluate",
    "format_comparisons",
    "format_results",
    "format_table",
    "load_query_pool",
    "per_fold_rankings",
    "run_benchmark",
    "runs_required",
]
