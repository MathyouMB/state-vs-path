"""Parses the raw datasets and prepares the corpus with them."""

from .prepare import PrepareStep, prepare_corpus
from .sources.registry import DATASETS, METRICA_GAMES, SYNTHETIC_DATASETS, Dataset

__all__ = [
    "DATASETS",
    "METRICA_GAMES",
    "SYNTHETIC_DATASETS",
    "Dataset",
    "PrepareStep",
    "prepare_corpus",
]
