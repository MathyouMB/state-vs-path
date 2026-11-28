"""``stratalign benchmark``: exact k-NN speed and pruning as the corpus grows (P4-b).

    stratalign benchmark                                   # multi_agent at 10^4, 10^5, 10^6
    stratalign benchmark --method ball --sizes 10000 100000
    stratalign benchmark --datasets metrica idsse --sizes 5000 --queries 10

Reads the prepared corpus, grows it with augmented variants of its situations (speed
only, never quality: docs/decisions.md, D15) and times ``FeatureIndex`` searches at each
size. Results go to ``<output-dir>/<method>/results.csv`` and ``run.json``, with the
hardware. The work is done by ``nearest_neighbor_retrieval_algorithms.benchmark``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dataset_loaders.registry import DATASETS
from evaluation.corpus import load_corpus
from nearest_neighbor_retrieval_algorithms.benchmark import (
    DEFAULT_SIZES,
    METHOD_NAMES,
    BenchmarkConfig,
    format_results,
    run_benchmark,
    write_benchmark,
)

from .prepare import DEFAULT_CORPUS_DIR

DEFAULT_OUTPUT_DIR = Path("outputs") / "benchmark"


def add_parser(commands: Any) -> None:
    """Register ``benchmark`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "benchmark",
        help="time exact k-NN search on corpora grown to 10^5-10^6 situations",
        description=(
            "Grow the corpus with augmented situations (speed only, D15) and time exact "
            "FeatureIndex searches at each size, checking a few against exhaustive search."
        ),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="datasets whose situations seed the corpus (default: all)",
    )
    parser.add_argument(
        "--method",
        choices=list(METHOD_NAMES),
        default=BenchmarkConfig.method,
        help=f"distance to search with (default: {BenchmarkConfig.method})",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help=f"corpus sizes (default: {' '.join(map(str, DEFAULT_SIZES))})",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=BenchmarkConfig.queries,
        help=f"real situations timed as queries (default: {BenchmarkConfig.queries})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=BenchmarkConfig.k,
        help=f"neighbours (default: {BenchmarkConfig.k})",
    )
    parser.add_argument(
        "--verify",
        type=int,
        default=BenchmarkConfig.verify,
        help=(
            "queries per size also checked against an exhaustive search "
            f"(default: {BenchmarkConfig.verify})"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=BenchmarkConfig.seed, help="augmentation and query seed"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"results go to <output-dir>/<method>/ (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.set_defaults(run=run)


def to_config(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        method=args.method,
        sizes=tuple(args.sizes),
        queries=args.queries,
        k=args.k,
        verify=args.verify,
        seed=args.seed,
    )


def run(args: argparse.Namespace) -> int:
    config = to_config(args)  # validate the settings before any slow work
    print(f"Loading the prepared corpus ({', '.join(args.datasets)}) from {args.corpus}")
    corpus = load_corpus(args.corpus, args.datasets)
    print(f"{len(corpus.situations)} real situations from {len(corpus.matches)} matches\n")
    result = run_benchmark(list(corpus.situations), corpus.teams, config, on_progress=print)
    hw = result.hardware
    print(f"\n{config.method}, k={config.k}, {config.queries} queries, one core ({hw['cpu']})")
    print(format_results(result))
    output_dir = args.output_dir / config.method
    written = write_benchmark(result, output_dir)
    print(f"\nSaved {', '.join(p.name for p in written)} to {output_dir}")
    return 0
