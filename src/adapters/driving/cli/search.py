"""``svp search``: the precedents of one moment of a match (P4-c, from a terminal).

    svp search --match Sample_Game_1 --period 1 --at 12:34
    svp search --match Sample_Game_1 --period 2 --at 3:05.5 --methods interaction
    svp search --match Sample_Game_1 --possessions          # list them, then pick
    svp search --match Sample_Game_1 --at 12:34 --json      # what the live browser gets

The possession in progress at that moment, from its first frame up to the moment (at
most its first 5 s), is the query. Under each distance it prints the k nearest
situations from *other* matches, compared over the same number of frames, and the
outcome forecasts their labels give, as the live browser (``live_browser``) shows
them. Both use ``precedent_search``.

Times are the clock of the period (from its first frame), as in the live browser.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from precedent_search import (
    DEFAULT_K,
    LiveMatch,
    LiveQuery,
    MethodSearch,
    NoQuery,
    PrecedentSearch,
    outcome_dict,
    query_dict,
    result_dict,
)
from prepared_corpus import PreparedCorpus
from soccer_situation_domain import FRAME_RATE_HZ

from .moments import add_moment_arguments, clock, describe_moment, load_moment_match

PRECEDENTS_SHOWN = 5
# The forecast table's columns: the target, the class, one per distance, the base rate.
TARGET_WIDTH = 16
CLASS_WIDTH = 12
BASE_RATE_WIDTH = 8


def add_parser(commands: Any) -> None:
    """Register ``search`` on the ``svp`` subcommand parser."""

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
        lines.append(" " * (TARGET_WIDTH + CLASS_WIDTH) + methods + f"{'base':>{BASE_RATE_WIDTH}}")
        for target_index, forecast in enumerate(searched[0].forecasts):
            for class_index, class_name in enumerate(forecast.classes):
                target = forecast.target if class_index == 0 else ""
                probabilities = "".join(
                    f"{result.forecasts[target_index].probabilities[class_index]:>{width}.0%}"
                    for result in searched
                )
                base_rate = forecast.base_rate[class_index]

                lines.append(
                    f"{target:<{TARGET_WIDTH}}{class_name:<{CLASS_WIDTH}}"
                    f"{probabilities}{base_rate:>{BASE_RATE_WIDTH}.0%}"
                )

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


def _print_nothing_to_search(query: NoQuery, where: str, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"query": query_dict(query), "results": []}, indent=2))
    else:
        print(f"{where}\nNothing to search: {query.reason}")


def _load_search(args: argparse.Namespace) -> PrecedentSearch:
    """The corpus indexed for every distance searched; with ``--json``, without progress."""

    started = time.perf_counter()
    quiet = args.json

    search = PrecedentSearch.load(
        PreparedCorpus(args.corpus),
        args.datasets,
        args.methods,
        on_progress=None if quiet else _print_progress,
    )
    if not quiet:
        print(f"ready in {time.perf_counter() - started:.1f} s\n")

    return search


def _print_json(
    query: LiveQuery, actual: dict[str, Any] | None, results: list[MethodSearch]
) -> None:
    payload = {
        "query": query_dict(query),
        "actual": actual,
        "results": [result_dict(result) for result in results],
    }
    print(json.dumps(payload, indent=2))


def _print_report(
    where: str, query: LiveQuery, actual: dict[str, Any] | None, results: list[MethodSearch]
) -> None:
    """The query, the forecasts and precedents under each distance, and what happened."""

    seconds = query.frames / FRAME_RATE_HZ
    state = "the whole 5 s situation" if query.complete else f"its first {seconds:.1f} s of 5 s"

    print(where)
    print(f"{query.team} in possession since {clock(query.start_row)}: searching with {state}\n")
    print(format_results(results))
    print(f"\nwhat happened (next action / possession end / final third): {_labels(actual)}")


def run(args: argparse.Namespace) -> int:
    prepared, match = load_moment_match(args)
    live = LiveMatch(match)
    if args.possessions:
        _print_possessions(live, args.period)
        return 0

    if args.at is None:
        raise SystemExit("give --at MM:SS (or --possessions to list the possessions)")

    query = live.query_at(args.period, args.at)
    where = describe_moment(prepared.dataset, args)
    if not isinstance(query, LiveQuery):
        _print_nothing_to_search(query, where, args.json)
        return 1

    search = _load_search(args)
    results = search.search(query, k=args.k, exclude_own_match=not args.include_own_match)
    actual = outcome_dict(search.outcome(query.corpus_key))
    if args.json:
        _print_json(query, actual, results)
    else:
        _print_report(where, query, actual, results)

    return 0
