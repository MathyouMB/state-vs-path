"""``stratalign prepare``: load the raw datasets and write the prepared corpus.

    stratalign prepare                            # every dataset
    stratalign prepare --datasets metrica idsse   # only some
    stratalign prepare --overwrite                # rewrite matches already prepared

The work is done by ``dataset_loaders.prepared.prepare_corpus``, which also describes
the file format.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dataset_loaders.prepared import PrepareStep, prepare_corpus
from dataset_loaders.sources.registry import DATASETS

DEFAULT_RAW_DIR = Path("data") / "raw"
DEFAULT_CORPUS_DIR = Path("outputs") / "corpus"


def add_parser(commands: Any) -> None:
    """Register ``prepare`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "prepare",
        help="load the raw datasets and write the prepared corpus",
        description=(
            "Load each dataset's matches from the raw data, normalised to the shared domain "
            "types, and write one folder per match (match.json + tracking.npz)."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="datasets to prepare (default: all)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"the raw data directory (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"where to write the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rewrite matches that are already prepared (default: skip them)",
    )
    parser.set_defaults(run=run)


def _print_step(step: PrepareStep) -> None:
    print(f"  {step.action:<8} {step.dataset:<12} {step.match_id:<16} {step.seconds:6.1f}s")


def run(args: argparse.Namespace) -> int:
    print(f"Preparing {', '.join(args.datasets)} from {args.raw_dir} into {args.out}")
    steps = prepare_corpus(
        args.raw_dir, args.out, args.datasets, overwrite=args.overwrite, on_step=_print_step
    )
    if not steps:
        print(f"No matches found. Is the raw data in {args.raw_dir}?")
        return 1
    written = sum(step.action == "written" for step in steps)
    print(f"Done: {written} written, {len(steps) - written} already prepared.")
    return 0
