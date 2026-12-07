"""Prepare the unified corpus: load every raw match and save it in the shared format.

``stratalign prepare`` runs ``prepare_corpus``. Each match is loaded by its dataset's parser
(``sources``) and written by ``unified_corpus.matches``, which describes the files.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from unified_corpus.matches import is_prepared, write_match

from .sources.registry import DATASETS, SYNTHETIC_DATASETS

type PrepareAction = Literal["written", "skipped"]


@dataclass(frozen=True)
class PrepareStep:
    """What ``prepare_corpus`` did with one match."""

    dataset: str
    match_id: str
    action: PrepareAction
    seconds: float


def prepare_corpus(
    raw_root: Path,
    corpus_dir: Path,
    datasets: Sequence[str],
    *,
    overwrite: bool = False,
    synthetic: bool = False,
    on_step: Callable[[PrepareStep], None] | None = None,
) -> list[PrepareStep]:
    """Load every match of ``datasets`` from ``raw_root`` and write it to ``corpus_dir``.

    ``datasets`` are corpus datasets, or with ``synthetic`` set, synthetic ones
    (``SYNTHETIC_DATASETS``), which belong in a folder of their own. A match that is
    already prepared is skipped unless ``overwrite`` is set. ``on_step`` is called after
    each match, for progress output.
    """

    registry = SYNTHETIC_DATASETS if synthetic else DATASETS
    unknown = [name for name in datasets if name not in registry]
    if unknown:
        raise ValueError(f"unknown datasets {unknown}; choose from {sorted(registry)}")

    steps: list[PrepareStep] = []
    for name in datasets:
        dataset = registry[name]
        for match_id in dataset.list_matches(raw_root):
            start = time.perf_counter()
            action: PrepareAction
            if overwrite or not is_prepared(corpus_dir, name, match_id):
                write_match(dataset.load_match(raw_root, match_id), name, corpus_dir)
                action = "written"
            else:
                action = "skipped"
            step = PrepareStep(name, match_id, action, time.perf_counter() - start)
            steps.append(step)
            if on_step is not None:
                on_step(step)
    return steps
