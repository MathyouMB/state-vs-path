"""Parses the raw datasets into matches."""

from .registry import DATASETS, METRICA_GAMES, SYNTHETIC_DATASETS, Dataset, raw_sources

__all__ = [
    "DATASETS",
    "METRICA_GAMES",
    "SYNTHETIC_DATASETS",
    "Dataset",
    "raw_sources",
]
