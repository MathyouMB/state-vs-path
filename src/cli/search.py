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
from dataset_loaders.registry import DATASETS
from evaluation.precedent_search import (
    DEFAULT_K,
    SEARCH_METHODS,
    LiveMatch,
    LiveQuery,
    MethodSearch,
    PrecedentSearch,
    outcome_dict,
    query_dict,
    result_dict,
)
from soccer_situation_domain.tracking import FRAME_RATE_HZ

from .prepare import DEFAULT_CORPUS_DIR

SHOWN = 5  # precedents printed per distance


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
    parser.add_argument("--match", required=True, help="the match ID (as in the corpus browser)")
    parser.add_argument(
        "--dataset", choices=list(DATASETS), help="its dataset, if the ID is ambiguous"
    )
    parser.add_argument("--period", type=int, default=1, help="period (default: 1)")
    parser.add_argument(
        "--at", type=clock_row, help="the moment, as MM:SS, MM:SS.s or seconds into the period"
    )
    parser.add_argument("--possessions", action="store_true", help="list the period's possessions")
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
        "--k", type=int, default=DEFAULT_K, help=f"neighbours (default: {DEFAULT_K})"
    )
    parser.add_argument(
        "--include-own-match",
        action="store_true",
        help="also retrieve from the query's own match (the evaluation never does)",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.set_defaults(run=run)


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
        m
        for m in list_prepared(corpus_dir)
        if m.match_id == match_id and dataset in (None, m.dataset)
    ]
    if not found:
        raise SystemExit(f"no prepared match {match_id!r} in {corpus_dir}")
    if len(found) > 1:
        raise SystemExit(f"{match_id!r} is in {[m.dataset for m in found]}; give --dataset")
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


def _labels(outcome: dict[str, Any] | None) -> str:
    if outcome is None:
        return "not labelled"
    return " / ".join("-" if v is None else str(v) for v in outcome.values())


def format_results(results: list[MethodSearch], shown: int = SHOWN) -> str:
    """The forecasts side by side, then each distance's nearest precedents."""

    ok = [r for r in results if r.error is None]
    lines = []
    if ok:
        width = max(len(r.method) for r in ok) + 2
        lines.append(" " * 28 + "".join(f"{r.method:>{width}}" for r in ok) + f"{'base':>8}")
        for i, forecast in enumerate(ok[0].forecasts):
            for c, name in enumerate(forecast.classes):
                label = f"{forecast.target if c == 0 else '':<16}{name:<12}"
                values = "".join(f"{r.forecasts[i].probabilities[c]:>{width}.0%}" for r in ok)
                lines.append(label + values + f"{forecast.base_rate[c]:>8.0%}")
    for r in results:
        lines.append("")
        if r.error is not None:
            lines.append(f"{r.method}: could not search ({r.error})")
            continue
        lines.append(
            f"{r.method}: {r.scored} of {r.candidates} candidates scored exactly, "
            f"{1000 * r.seconds:.1f} ms"
        )
        for rank, p in enumerate(r.precedents[:shown], start=1):
            name = f"{p.dataset}/{p.key[0]}"
            lines.append(
                f"  {rank:>2}  {name:<30} P{p.period} {clock(p.start_row)}"
                f"  d={p.distance:7.3f}  {_labels(outcome_dict(p.outcome))}"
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
        on_progress=None if quiet else lambda m: None if m.startswith("loading") else print(m),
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
