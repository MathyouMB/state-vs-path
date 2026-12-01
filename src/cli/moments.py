"""The options that pick a moment of a match, shared by ``stratalign search`` and ``figure``.

Times are the clock of the period (from its first frame), as in the live browser.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_loaders.prepared import PreparedMatch, list_prepared
from dataset_loaders.sources.registry import DATASETS
from precedent_search.search import SEARCH_METHODS
from soccer_situation_domain.match import Match
from soccer_situation_domain.tracking import FRAME_RATE_HZ

from .prepare import DEFAULT_CORPUS_DIR


def add_moment_arguments(parser: argparse.ArgumentParser) -> None:
    """The options that pick a moment of a match and the corpus searched for it."""

    parser.add_argument("--match", required=True, help="the match ID (as in the live browser)")
    parser.add_argument(
        "--dataset", choices=list(DATASETS), help="its dataset, if the ID is ambiguous"
    )
    parser.add_argument("--period", type=int, default=1, help="period (default: 1)")
    parser.add_argument(
        "--at", type=clock_row, help="the moment, as MM:SS, MM:SS.s or seconds into the period"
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
        help="datasets searched (default: every prepared one)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(SEARCH_METHODS),
        default=list(SEARCH_METHODS),
        help="distances searched (default: all four)",
    )
    parser.add_argument(
        "--include-own-match",
        action="store_true",
        help="also retrieve from the query's own match (the evaluation never does)",
    )


def clock_row(text: str) -> int:
    """``MM:SS``, ``MM:SS.s`` or plain seconds, as a row index at 25 Hz."""

    try:
        minutes, _, seconds = text.rpartition(":")
        total = (float(minutes) * 60 if minutes else 0.0) + float(seconds)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a time: {text!r} (use MM:SS)") from None
    if total < 0:
        raise argparse.ArgumentTypeError(f"time must not be negative: {text!r}")
    return round(total * FRAME_RATE_HZ)


def clock(row: int) -> str:
    seconds = max(0, row) / FRAME_RATE_HZ
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def find_match(corpus_dir: Path, match_id: str, dataset: str | None) -> PreparedMatch:
    found = [
        prepared
        for prepared in list_prepared(corpus_dir)
        if prepared.match_id == match_id and dataset in (None, prepared.dataset)
    ]
    if not found:
        raise SystemExit(f"no prepared match {match_id!r} in {corpus_dir}")
    if len(found) > 1:
        datasets = [prepared.dataset for prepared in found]
        raise SystemExit(f"{match_id!r} is in {datasets}; give --dataset")
    return found[0]


def load_moment_match(args: argparse.Namespace) -> tuple[PreparedMatch, Match]:
    """The prepared match ``--match`` names, and the match loaded from it; exits if the match
    has no ``--period``."""

    prepared = find_match(args.corpus, args.match, args.dataset)
    match = prepared.load()
    if args.period not in match.tracking:
        raise SystemExit(f"{args.match} has periods {sorted(match.tracking)}, not {args.period}")
    return prepared, match


def describe_moment(dataset: str, args: argparse.Namespace) -> str:
    """The moment ``--match``, ``--period`` and ``--at`` pick, as printed above its results."""

    return f"{dataset}/{args.match} · period {args.period} · {clock(args.at)}"
