"""``stratalign evaluate``: the predictive-validity evaluation (docs/decisions.md, D6).

    stratalign evaluate                                   # every dataset, every method
    stratalign evaluate --datasets metrica                # a quick run (~1 min)
    stratalign evaluate --methods ball interaction --targets final_third
    stratalign evaluate --config runs/full.toml           # settings from a file

Reads the prepared corpus (run ``stratalign prepare`` first). For every situation it
retrieves the k nearest situations from *other* matches with each method, forecasts
from their outcomes, and scores the forecasts against what happened. When SoccerTrack
is included, the run is repeated without it (D8), into ``<output-dir>/without_soccertrack``.

A ``--config`` file is TOML whose keys are the option names, for example::

    datasets = ["metrica", "idsse", "pff"]
    methods = ["ball", "multi_agent", "interaction"]
    workers = 14

Options given on the command line override the file. The settings actually used are
written to ``run.json`` next to the results.

The work is done by ``evaluation.run``; this module only handles the command line.
"""

from __future__ import annotations

import argparse
import os
import time
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dataset_loaders.registry import DATASETS
from evaluation.corpus import EvaluationCorpus, load_corpus
from evaluation.methods import BRUTE, METHODS, RETRIEVERS
from evaluation.report import format_comparisons, format_table
from evaluation.run import (
    K_GRID,
    MAX_NEIGHBOURS,
    PRIMARY_K,
    EvaluationConfig,
    evaluate,
    runs_required,
    write_result,
)
from evaluation.targets import TARGET_NAMES

from .prepare import DEFAULT_CORPUS_DIR

DEFAULT_OUTPUT_DIR = Path("outputs") / "evaluation"
DEFAULT_WORKERS = max(1, (os.cpu_count() or 1) - 2)
PATH_OPTIONS = ("corpus", "output_dir")
PROGRESS_EVERY = 250


def add_parser(commands: Any) -> None:
    """Register ``evaluate`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "evaluate",
        help="score how well retrieved precedents forecast what happens next",
        description=(
            "Leave-one-match-out evaluation: each situation's k nearest situations from "
            "other matches forecast its outcome, scored by Brier score and log-loss "
            "against the base rate and ball-only retrieval."
        ),
    )
    data = parser.add_argument_group("data")
    data.add_argument("--config", type=Path, help="TOML file of option values (see --help)")
    data.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )
    data.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="datasets to evaluate on (default: all)",
    )
    data.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"where to write the results (default: {DEFAULT_OUTPUT_DIR})",
    )

    method = parser.add_argument_group("methods and targets")
    method.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help="retrieval methods to compare (default: all)",
    )
    method.add_argument(
        "--targets",
        nargs="+",
        choices=list(TARGET_NAMES),
        default=list(TARGET_NAMES),
        help="outcomes to forecast (default: all)",
    )

    protocol = parser.add_argument_group("protocol (defaults are fixed in advance, D6)")
    protocol.add_argument(
        "--k", type=int, default=PRIMARY_K, help=f"primary k (default: {PRIMARY_K})"
    )
    protocol.add_argument(
        "--k-grid",
        type=int,
        nargs="+",
        default=list(K_GRID),
        help=f"k values reported as a sensitivity check (default: {' '.join(map(str, K_GRID))})",
    )
    protocol.add_argument(
        "--prior-strength",
        type=float,
        default=EvaluationConfig.prior_strength,
        help="pseudo-observations shrinking each forecast toward the base rate (default: 1.0)",
    )
    protocol.add_argument(
        "--max-neighbours",
        type=int,
        default=MAX_NEIGHBOURS,
        help=f"neighbours ranked per query; must exceed every k (default: {MAX_NEIGHBOURS})",
    )
    protocol.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=EvaluationConfig.bootstrap_resamples,
        help="paired-bootstrap resamples per comparison (default: 2000)",
    )
    protocol.add_argument(
        "--seed", type=int, default=EvaluationConfig.seed, help="bootstrap seed (default: 0)"
    )

    speed = parser.add_argument_group("speed")
    speed.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"processes for ranking; results are identical (default: {DEFAULT_WORKERS})",
    )
    speed.add_argument(
        "--retriever",
        choices=list(RETRIEVERS),
        default=BRUTE,
        help=(
            "how neighbours are found; results are identical: 'cascade' skips candidates "
            "a lower bound rules out (ball, multi_agent) (default: brute)"
        ),
    )
    parser.set_defaults(run=run, resolve=resolve, parser=parser)


def config_file_defaults(path: Path, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Option values from a TOML file, keyed like argparse destinations."""

    with path.open("rb") as handle:
        values = tomllib.load(handle)
    known = {a.dest for a in parser._actions} - {"help", "config", "run", "resolve", "parser"}
    defaults = {key.replace("-", "_"): value for key, value in values.items()}
    unknown = sorted(set(defaults) - known)
    if unknown:
        raise SystemExit(f"{path}: unknown options {unknown}; choose from {sorted(known)}")
    for key in PATH_OPTIONS:
        if key in defaults:
            defaults[key] = Path(defaults[key])
    return defaults


def resolve(args: argparse.Namespace, argv: Sequence[str]) -> argparse.Namespace:
    """Re-parse with the config file's values as defaults, so the command line wins.

    ``argv`` is the whole command line, starting with the subcommand's name.
    """

    if args.config is None:
        return args
    parser: argparse.ArgumentParser = args.parser
    parser.set_defaults(**config_file_defaults(args.config, parser))
    return parser.parse_args(list(argv)[list(argv).index(args.command) + 1 :])


def to_config(args: argparse.Namespace) -> EvaluationConfig:
    return EvaluationConfig(
        methods=tuple(args.methods),
        targets=tuple(args.targets),
        k=args.k,
        k_grid=tuple(args.k_grid),
        prior_strength=args.prior_strength,
        max_neighbours=args.max_neighbours,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        workers=args.workers,
        retriever=args.retriever,
    )


def _print_corpus(label: str, corpus: EvaluationCorpus) -> None:
    title = "Corpus" if not label else f"Corpus {label.replace('_', ' ')}"
    print(f"\n{title}: {len(corpus.situations)} situations from {len(corpus.matches)} matches")
    for reason, count in corpus.excluded.most_common():
        print(f"  excluded  {count:>5}  {reason}")


def _progress_printer() -> Callable[[str, int, int], None]:
    starts: dict[str, float] = {}

    def report(method: str, done: int, total: int) -> None:
        start = starts.setdefault(method, time.perf_counter())
        if done == total or done % PROGRESS_EVERY == 0:
            print(f"  {method:<30} {done:>5}/{total}  ({time.perf_counter() - start:.0f}s)")

    return report


def run(args: argparse.Namespace) -> int:
    config = to_config(args)  # validate the settings before any slow work
    print(f"Loading the prepared corpus ({', '.join(args.datasets)}) from {args.corpus}")
    corpus = load_corpus(args.corpus, args.datasets)

    for label, run_corpus in runs_required(corpus):
        _print_corpus(label, run_corpus)
        print("\nRanking precedents (other matches only):")
        result = evaluate(run_corpus, config, on_progress=_progress_printer())
        for target_result in result.targets.values():
            print(format_table(target_result.target, target_result.by_k, config.k))
            print(format_comparisons(target_result.comparisons))
        output_dir = args.output_dir / label if label else args.output_dir
        written = write_result(result, output_dir)
        print(f"\nSaved {', '.join(p.name for p in written)} to {output_dir}")
    return 0
