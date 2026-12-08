"""The experiments: corpus, accuracy protocol, forecasting and speed benchmark."""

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
from .corpus import EvaluationCorpus, build_corpus, load_corpus
from .forecasting.prediction import (
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    base_rate,
    precedent_distribution,
)
from .forecasting.scoring import calibration_bins
from .methods import BRUTE, METHODS, RETRIEVERS
from .outcome_targets import TARGET_NAMES, targets
from .protocol import Target, held_out_base_rate, per_fold_rankings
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

__all__ = [
    "BASE",
    "BRUTE",
    "CLASSIFIERS",
    "DEFAULT_PRIOR_STRENGTH",
    "DEFAULT_SIZES",
    "INDEX_KINDS",
    "K_GRID",
    "MAX_NEIGHBOURS",
    "METHODS",
    "METHOD_NAMES",
    "PRIMARY_K",
    "RETRIEVERS",
    "TARGET_NAMES",
    "BenchmarkConfig",
    "BenchmarkResult",
    "Comparison",
    "EvaluationConfig",
    "EvaluationCorpus",
    "EvaluationResult",
    "GrowingUpdate",
    "Scored",
    "SizeResult",
    "Target",
    "TargetResult",
    "base_rate",
    "build_corpus",
    "calibration_bins",
    "evaluate",
    "format_comparisons",
    "format_results",
    "format_table",
    "held_out_base_rate",
    "load_corpus",
    "load_query_pool",
    "per_fold_rankings",
    "precedent_distribution",
    "run_benchmark",
    "runs_required",
    "targets",
]
