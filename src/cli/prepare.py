"""``stratalign prepare``: load the raw datasets and write the prepared corpus.

    stratalign prepare                            # every dataset
    stratalign prepare --datasets metrica idsse   # only some
    stratalign prepare --overwrite                # rewrite matches already prepared
    stratalign prepare --synthetic                # Google Research Football, apart from the corpus

The work is done by ``corpus_preparation``. ``prepared_corpus.matches`` describes the files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from corpus_preparation import PrepareStep, prepare_corpus
from dataset_loaders import raw_sources
from prepared_corpus import PreparedCorpus
from soccer_situation_domain import CORPUS_DATASETS, SYNTHETIC_DATASETS

DEFAULT_RAW_DIR = Path("data") / "raw"
DEFAULT_CORPUS_DIR = Path("outputs") / "corpus"
DEFAULT_SYNTHETIC_DIR = Path("outputs") / "synthetic"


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
        choices=[*CORPUS_DATASETS, *SYNTHETIC_DATASETS],
        default=list(CORPUS_DATASETS),
        help="datasets to prepare (default: every corpus dataset, or with --synthetic every "
        "synthetic one)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help=f"prepare synthetic play ({', '.join(SYNTHETIC_DATASETS)}) instead of the corpus, "
        f"by default into {DEFAULT_SYNTHETIC_DIR}; it is never searched as precedents",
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
        help=f"where to write the prepared matches (default: {DEFAULT_CORPUS_DIR}; with "
        f"--synthetic, {DEFAULT_SYNTHETIC_DIR}, never the corpus folder)",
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
    known = SYNTHETIC_DATASETS if args.synthetic else CORPUS_DATASETS
    datasets, out = args.datasets, args.out
    if args.synthetic:
        # Synthetic play must not land in the corpus folder (D15), so the corpus defaults
        # give way to the synthetic ones.
        if datasets == list(CORPUS_DATASETS):
            datasets = list(SYNTHETIC_DATASETS)
        if out == DEFAULT_CORPUS_DIR:
            out = DEFAULT_SYNTHETIC_DIR
    wrong = [name for name in datasets if name not in known]
    if wrong:
        kind = "corpus" if args.synthetic else "synthetic"
        flag = "without" if args.synthetic else "with"
        print(f"{', '.join(wrong)} is {kind} data; prepare it {flag} --synthetic")
        return 2
    print(f"Preparing {', '.join(datasets)} from {args.raw_dir} into {out}")
    steps = prepare_corpus(
        raw_sources(args.raw_dir, datasets, synthetic=args.synthetic),
        PreparedCorpus(out),
        overwrite=args.overwrite,
        on_step=_print_step,
    )
    if not steps:
        print(f"No matches found. Is the raw data in {args.raw_dir}?")
        return 1
    written = sum(step.action == "written" for step in steps)
    print(f"Done: {written} written, {len(steps) - written} already prepared.")
    return 0
