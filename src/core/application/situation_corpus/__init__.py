"""Turns matches into labelled situations, the targets to forecast and the forecasts."""

from .corpus import CORPUS_DATASETS, EvaluationCorpus, build_corpus, load_corpus
from .outcome_targets import TARGET_NAMES, Target, held_out_base_rate, targets
from .prediction import DEFAULT_PRIOR_STRENGTH, PRIMARY_K, base_rate, precedent_distribution

__all__ = [
    "CORPUS_DATASETS",
    "DEFAULT_PRIOR_STRENGTH",
    "PRIMARY_K",
    "TARGET_NAMES",
    "EvaluationCorpus",
    "Target",
    "base_rate",
    "build_corpus",
    "held_out_base_rate",
    "load_corpus",
    "precedent_distribution",
    "targets",
]
