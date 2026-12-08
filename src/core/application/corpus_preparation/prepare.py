"""Prepare the corpus: load every raw match and save it in the shared format.

``stratalign prepare`` runs ``prepare_corpus``. The raw matches come from ``MatchSource``s (the
parsers in ``dataset_loaders``) and go into a ``MatchStore`` (``prepared_corpus``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from match_ports import MatchSource, MatchStore

type PrepareAction = Literal["written", "skipped"]


@dataclass(frozen=True)
class PrepareStep:
    """What ``prepare_corpus`` did with one match."""

    dataset: str
    match_id: str
    action: PrepareAction
    seconds: float


def prepare_corpus(
    sources: Sequence[MatchSource],
    store: MatchStore,
    *,
    overwrite: bool = False,
    on_step: Callable[[PrepareStep], None] | None = None,
) -> list[PrepareStep]:
    """Load every match of the ``sources`` and save it in the ``store``.

    A match that is already there is skipped unless ``overwrite`` is set. ``on_step`` is called
    after each match, for progress output.
    """

    steps: list[PrepareStep] = []
    for source in sources:
        for match_id in source.list_matches():
            start = time.perf_counter()
            action: PrepareAction
            if overwrite or not store.has(source.dataset, match_id):
                store.save(source.load_match(match_id), source.dataset)
                action = "written"
            else:
                action = "skipped"

            step = PrepareStep(source.dataset, match_id, action, time.perf_counter() - start)
            steps.append(step)
            if on_step is not None:
                on_step(step)

    return steps
