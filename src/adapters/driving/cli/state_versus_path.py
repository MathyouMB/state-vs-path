"""``stratalign state-versus-path``: the state-versus-path grid on the development matches.

    stratalign state-versus-path                       # the grid, end_state and the sanity check
    stratalign state-versus-path --workers 14 --name state-versus-path

Each of ``ball``, ``multi_agent`` and ``interaction`` is scored with every frame under DTW,
every frame aligned without DTW, the last 1 s aligned, and the last frame alone, with
``end_state`` beside them as a reference (``evaluation.state_versus_path``). The protocol is
``stratalign evaluate``'s (D6): leave one match out, k = 20, 5 s situations. Only the development
matches are read (D39); the test matches stay reserved. The sanity check scores the last 0.2 s
too, and compares the neighbouring settings' frames, distances, neighbours and forecasts.

The run goes into a new timestamped folder under ``--runs-dir``, with ``evaluation.json``
describing it, and ``grid.csv``, ``tables.md`` and ``sanity.json``
(``run_records.write_state_versus_path``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation import (
    ALL_METHODS,
    CELLS,
    DEVELOPMENT_MATCHES,
    MAX_NEIGHBOURS,
    RETRIEVERS,
    TEST_MATCHES,
    FramesRead,
    GridResult,
    MethodComparison,
    compare_methods,
    cross_match_pairs,
    frames_read,
    run_grid,
    sanity_pairs,
)
from prepared_corpus import PreparedCorpus
from run_records import (
    COMPLETE,
    FAILED,
    finish_record,
    git_state,
    start_record,
    write_record,
    write_state_versus_path,
)
from situation_corpus import (
    CORPUS_DATASETS,
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    EvaluationCorpus,
    load_corpus,
)
from soccer_situation_domain import PREFIX_SECONDS

from .evaluate import DEFAULT_RUNS_DIR, DEFAULT_WORKERS, progress_printer
from .prepare import DEFAULT_CORPUS_DIR
from .run_folders import command_line, output_folder

SANITY_DISTANCE_PAIRS = 2000
SANITY_FRAME_SITUATIONS = 500


@dataclass(frozen=True)
class GridConfig:
    """The run's settings, as saved in ``evaluation.json``."""

    methods: tuple[str, ...] = ALL_METHODS
    matches: tuple[str, ...] = tuple(sorted(DEVELOPMENT_MATCHES))
    situation_seconds: float = PREFIX_SECONDS
    k: int = PRIMARY_K
    prior_strength: float = DEFAULT_PRIOR_STRENGTH
    max_neighbours: int = MAX_NEIGHBOURS
    workers: int = 1
    retriever: str = "cascade"
    sanity_distance_pairs: int = SANITY_DISTANCE_PAIRS
    sanity_frame_situations: int = SANITY_FRAME_SITUATIONS
    seed: int = 0
    notes: dict[str, str] = field(
        default_factory=lambda: {
            "partition": "development matches only (D39); no test match is loaded into the run",
            "end_state": "its scales were fitted on the tracking of all 83 matches, no labels (D36)",
        }
    )


def add_parser(commands: Any) -> None:
    """Register ``state-versus-path`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "state-versus-path",
        help="score the state-versus-path grid on the development matches",
        description=(
            "Ball-only, multi-agent and interaction-aware retrieval, each over the whole 5 s "
            "with and without DTW, the last 1 s and the last frame, scored leave one match out "
            "on the development matches, with end_state as a reference and a sanity check."
        ),
    )

    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-dir", type=Path, help="write into this exact folder instead")
    parser.add_argument("--name", help="a label appended to the run folder's name")

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(ALL_METHODS),
        default=list(ALL_METHODS),
        help="the grid cells (similarity/temporal) and end_state; default: all of them",
    )

    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--retriever", choices=list(RETRIEVERS), default="cascade")
    parser.set_defaults(run=run)


def development_corpus(corpus_dir: Path, situation_seconds: float) -> EvaluationCorpus:
    """The evaluation corpus of every dataset, cut to the development matches."""

    corpus = load_corpus(PreparedCorpus(corpus_dir), CORPUS_DATASETS, situation_seconds)
    development = corpus.only_matches(DEVELOPMENT_MATCHES)
    if set(development.matches) & TEST_MATCHES:
        raise RuntimeError("a test match reached the development corpus")

    return development


def corpus_summary(corpus: EvaluationCorpus) -> str:
    """The partition, its matches and situations, by dataset."""

    by_dataset: dict[str, list[str]] = {}
    for match in corpus.matches:
        by_dataset.setdefault(corpus.datasets[match], []).append(match)

    parts = ", ".join(
        f"{dataset} {len(matches)} matches / "
        f"{sum(situation.match_id in matches for situation in corpus.situations)} situations"
        for dataset, matches in by_dataset.items()
    )

    return (
        f"Development matches only (D39): {len(corpus.matches)} matches, "
        f"{len(corpus.situations)} situations ({parts}). Test matches: not loaded."
    )


def sanity_check(
    result: GridResult, corpus: EvaluationCorpus, config: GridConfig
) -> tuple[list[FramesRead], list[MethodComparison]]:
    """The frames each grid cell reads, and the neighbouring settings compared."""

    situations = list(corpus.situations)
    checked = situations[: config.sanity_frame_situations]
    cells = [method for method in config.methods if method in CELLS]
    frames = [frames_read(cell, checked, corpus.teams) for cell in cells]

    compared = [
        (first, second)
        for first, second in sanity_pairs()
        if first in result.rankings and second in result.rankings
    ]

    pairs = cross_match_pairs(situations, config.sanity_distance_pairs, config.seed)
    comparisons = [
        compare_methods(result, corpus.teams, first, second, pairs) for first, second in compared
    ]

    return frames, comparisons


def start(args: argparse.Namespace, config: GridConfig) -> tuple[Path, dict[str, Any]]:
    """The run's folder and its record, written there with the status ``running``."""

    folder = output_folder(args)
    record = start_record(
        folder,
        name=args.name,
        command=command_line(args, "state-versus-path"),
        corpus_dir=args.corpus,
        datasets=CORPUS_DATASETS,
        config=config,
        git=git_state(),
    )

    write_record(folder, record)
    print(f"Writing this run to {folder}")
    return folder, record


def run(args: argparse.Namespace) -> int:
    config = GridConfig(methods=tuple(args.methods), workers=args.workers, retriever=args.retriever)

    print(f"Loading the development matches from {args.corpus}")
    corpus = development_corpus(args.corpus, config.situation_seconds)
    summary = corpus_summary(corpus)
    print(summary)

    folder, record = start(args, config)
    try:
        retriever = RETRIEVERS[config.retriever]()

        result = run_grid(
            corpus,
            config.methods,
            config.k,
            config.prior_strength,
            config.max_neighbours,
            config.workers,
            retriever,
            progress_printer(),
        )

        frames, comparisons = sanity_check(result, corpus, config)
        written = write_state_versus_path(result, frames, comparisons, summary, folder)
    except BaseException as error:
        write_record(folder, finish_record(record, FAILED, f"{type(error).__name__}: {error}"))
        raise

    record["runs"].append({"matches": len(corpus.matches), "situations": len(corpus.situations)})
    write_record(folder, finish_record(record, COMPLETE))
    print((folder / written[1].name).read_text())
    print(f"Saved {', '.join(path.name for path in written)} to {folder}")
    return 0
