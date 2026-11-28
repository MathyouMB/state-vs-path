"""``stratalign search``: the precedents of one moment of a match (P4-c, from a terminal).

    stratalign search --match Sample_Game_1 --period 1 --at 12:34
    stratalign search --match Sample_Game_1 --period 2 --at 3:05.5 --methods interaction
    stratalign search --match Sample_Game_1 --possessions          # list them, then pick
    stratalign search --match Sample_Game_1 --at 12:34 --json      # what the live browser gets

The possession in progress at that moment, from its first frame up to the moment (at
most its first 5 s), is the query. Under each distance it prints the k nearest
situations from *other* matches, compared over the same number of frames, and the
outcome forecasts their labels give, as the live browser (``tools/live_browser``) shows
them. Both use ``evaluation.precedent_search``.

Times are the clock of the period (from its first frame), as in the corpus browser.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from dataset_loaders.prepared import PreparedMatch, list_prepared
from dataset_loaders.sources.registry import DATASETS
from evaluation.precedent_search.live_match import LiveMatch, LiveQuery
from evaluation.precedent_search.search import (
    DEFAULT_K,
    SEARCH_METHODS,
    MethodSearch,
    PrecedentSearch,
)
from evaluation.precedent_search.serialise import outcome_dict, query_dict, result_dict
from soccer_situation_domain.tracking import FRAME_RATE_HZ

from .prepare import DEFAULT_CORPUS_DIR

PRECEDENTS_SHOWN = 5


def add_parser(commands: Any) -> None:
    """Register ``search`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "search",
        help="the precedents and forecasts of one moment of a match",
        description=(
            "Search the corpus with the possession in progress at one moment of a match, "
            "under each distance, and print its precedents and outcome forecasts."
        ),
    )
    add_moment_arguments(parser)
    parser.add_argument("--possessions", action="store_true", help="list the period's possessions")
    parser.add_argument(
        "--k", type=int, default=DEFAULT_K, help=f"neighbours (default: {DEFAULT_K})"
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.set_defaults(run=run)


def add_moment_arguments(parser: argparse.ArgumentParser) -> None:
    """The options that pick a moment of a match and the corpus searched for it."""

    parser.add_argument("--match", required=True, help="the match ID (as in the corpus browser)")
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
        help="distances searched (default: all three)",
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


def _print_possessions(live: LiveMatch, period: int) -> None:
    rows = live.possessions(period)
    print(f"{len(rows)} possessions in period {period}:")
    for start, end, segment in rows:
        length = (end - start + 1) / FRAME_RATE_HZ
        print(
            f"  {clock(start)}  {segment.possession.team_id:<4}  {length:5.1f} s  "
            f"{segment.start_reason.lower()} -> {segment.end_reason.lower().replace('_', ' ')}"
        )


def _print_progress(message: str) -> None:
    if not message.startswith("loading"):
        print(message)


def _labels(outcome: dict[str, Any] | None) -> str:
    if outcome is None:
        return "not labelled"
    return " / ".join("-" if label is None else str(label) for label in outcome.values())


def format_results(results: list[MethodSearch], shown: int = PRECEDENTS_SHOWN) -> str:
    """The forecasts side by side, then each distance's nearest precedents."""

    searched = [result for result in results if result.error is None]
    lines = []
    if searched:
        width = max(len(result.method) for result in searched) + 2
        methods = "".join(f"{result.method:>{width}}" for result in searched)
        lines.append(" " * 28 + methods + f"{'base':>8}")
        for target_index, forecast in enumerate(searched[0].forecasts):
            for class_index, class_name in enumerate(forecast.classes):
                target = forecast.target if class_index == 0 else ""
                probabilities = "".join(
                    f"{result.forecasts[target_index].probabilities[class_index]:>{width}.0%}"
                    for result in searched
                )
                base_rate = forecast.base_rate[class_index]
                lines.append(f"{target:<16}{class_name:<12}{probabilities}{base_rate:>8.0%}")
    for result in results:
        lines.append("")
        if result.error is not None:
            lines.append(f"{result.method}: could not search ({result.error})")
            continue
        lines.append(
            f"{result.method}: {result.scored} of {result.candidates} candidates scored "
            f"exactly, {1000 * result.seconds:.1f} ms"
        )
        for rank, precedent in enumerate(result.precedents[:shown], start=1):
            name = f"{precedent.dataset}/{precedent.key[0]}"
            lines.append(
                f"  {rank:>2}  {name:<30} P{precedent.period} {clock(precedent.start_row)}"
                f"  d={precedent.distance:7.3f}  {_labels(outcome_dict(precedent.outcome))}"
            )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    prepared = find_match(args.corpus, args.match, args.dataset)
    match = prepared.load()
    if args.period not in match.tracking:
        raise SystemExit(f"{args.match} has periods {sorted(match.tracking)}, not {args.period}")
    live = LiveMatch(match)
    if args.possessions:
        _print_possessions(live, args.period)
        return 0
    if args.at is None:
        raise SystemExit("give --at MM:SS (or --possessions to list the possessions)")

    query = live.query_at(args.period, args.at)
    where = f"{prepared.dataset}/{args.match} · period {args.period} · {clock(args.at)}"
    if not isinstance(query, LiveQuery):
        if args.json:
            print(json.dumps({"query": query_dict(query), "results": []}, indent=2))
        else:
            print(f"{where}\nNothing to search: {query.reason}")
        return 1

    started = time.perf_counter()
    quiet = args.json
    search = PrecedentSearch.load(
        args.corpus,
        args.datasets,
        args.methods,
        on_progress=None if quiet else _print_progress,
    )
    if not quiet:
        print(f"ready in {time.perf_counter() - started:.1f} s\n")
    results = search.search(query, k=args.k, exclude_own_match=not args.include_own_match)
    actual = outcome_dict(search.outcome(query.corpus_key))
    if args.json:
        payload = {
            "query": query_dict(query),
            "actual": actual,
            "results": [result_dict(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
        return 0

    seconds = query.frames / FRAME_RATE_HZ
    state = "the whole 5 s situation" if query.complete else f"its first {seconds:.1f} s of 5 s"
    print(where)
    print(f"{query.team} in possession since {clock(query.start_row)}: searching with {state}\n")
    print(format_results(results))
    print(f"\nwhat happened (next action / possession end / final third): {_labels(actual)}")
    return 0
