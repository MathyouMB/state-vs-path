"""``stratalign figure``: one moment's query and its nearest precedents, drawn on the pitch.

    stratalign figure --match Sample_Game_1 --period 1 --at 12:34
    stratalign figure --match Sample_Game_1 --at 12:34 --methods ball interaction
    stratalign figure --match Sample_Game_1 --at 12:34 --out outputs/figures/press.png

The query and the search are those of ``stratalign search``: the possession in progress
at that moment (at most its first 5 s), against situations from *other* matches, compared
over the same number of frames. The figure shows the query once, then one row per
distance with its three nearest precedents. Each panel draws the observed ball path solid
and the rest of the possession dashed (never used for similarity), with the players where
they are at the end of the observed part.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from precedent_search import LiveMatch, LiveQuery, MethodSearch, PrecedentSearch
from prepared_corpus import PreparedCorpus
from soccer_situation_domain import SituationWindow
from visualization import MAX_NEIGHBOURS_PER_ROW, PanelSpec, comparison_figure

from .moments import add_moment_arguments, clock, describe_moment, find_match, load_moment_match

DEFAULT_FIGURES_DIR = Path("outputs/figures")
FIGURE_DPI = 130
SCORE_FORMATS = {
    "ball": "DTW {:.2f} m/frame",
    "multi_agent": "score {:.4f}",
    "interaction": "score {:.4f}",
    "end_state": "score {:.2f}",
}


def add_parser(commands: Any) -> None:
    """Register ``figure`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "figure",
        help="draw one moment's query and its nearest precedents (PNG)",
        description=(
            "Search the corpus with the possession in progress at one moment of a match and "
            "save a pitch figure: the query, then the nearest precedents under each distance."
        ),
    )

    add_moment_arguments(parser)
    parser.add_argument(
        "--out",
        type=Path,
        help=f"the PNG written (default: {DEFAULT_FIGURES_DIR}/<match>_P<period>_<time>.png)",
    )
    parser.set_defaults(run=run)


def default_output(match_id: str, period: int, row: int) -> Path:
    """Where the figure of a moment goes unless ``--out`` says otherwise."""

    minutes, seconds = clock(row).split(":")
    return DEFAULT_FIGURES_DIR / f"{match_id}_P{period}_{minutes}m{seconds}s.png"


class PrecedentWindows:
    """Precedents cut from their prepared matches, each match loaded and segmented once."""

    def __init__(self, corpus_dir: Path) -> None:
        self.corpus_dir = corpus_dir
        self._matches: dict[tuple[str, str], LiveMatch] = {}

    def window(
        self, dataset: str, match_id: str, period: int, start_row: int, frames: int
    ) -> SituationWindow:
        key = (dataset, match_id)
        if key not in self._matches:
            prepared = find_match(self.corpus_dir, match_id, dataset)
            self._matches[key] = LiveMatch(prepared.load())
        return self._matches[key].window(period, start_row, frames)


def method_rows(
    results: list[MethodSearch], frames: int, windows: PrecedentWindows
) -> list[tuple[str, list[PanelSpec]]]:
    """One ``(method, panels)`` row per distance searched without error."""

    rows = []
    for result in results:
        if result.error is not None:
            print(f"{result.method}: could not search ({result.error})")
            continue

        panels = [
            PanelSpec(
                windows.window(
                    precedent.dataset,
                    precedent.key[0],
                    precedent.period,
                    precedent.start_row,
                    frames,
                ),
                f"{result.method} #{rank}",
                precedent.distance,
                SCORE_FORMATS[result.method],
            )
            for rank, precedent in enumerate(result.precedents, start=1)
        ]
        rows.append((result.method, panels))

    return rows


def _search(args: argparse.Namespace, query: LiveQuery) -> list[MethodSearch]:
    """The query's nearest precedents under each distance, as many as a row of panels holds."""

    started = time.perf_counter()
    search = PrecedentSearch.load(PreparedCorpus(args.corpus), args.datasets, args.methods)
    print(f"corpus indexed in {time.perf_counter() - started:.1f} s")
    return search.search(
        query, k=MAX_NEIGHBOURS_PER_ROW, exclude_own_match=not args.include_own_match
    )


def _draw_figure(
    live: LiveMatch,
    query: LiveQuery,
    rows: list[tuple[str, list[PanelSpec]]],
    where: str,
    include_own_match: bool,
) -> Figure:
    """The query, then a row of precedents per distance, under a title saying where it is."""

    query_panel = PanelSpec(live.window(query.period, query.start_row, query.frames), "Query")
    return comparison_figure(
        query_panel,
        rows,
        title=(
            f"{where}: {query.team} in possession. The nearest situations from "
            f"{'any' if include_own_match else 'other'} matches under each distance; "
            "scores are not comparable across rows."
        ),
    )


def run(args: argparse.Namespace) -> int:
    prepared, match = load_moment_match(args)
    if args.at is None:
        raise SystemExit("give --at MM:SS (`stratalign search --possessions` lists them)")

    live = LiveMatch(match)
    query = live.query_at(args.period, args.at)
    where = describe_moment(prepared.dataset, args)
    if not isinstance(query, LiveQuery):
        print(f"{where}\nNothing to draw: {query.reason}")
        return 1

    results = _search(args, query)
    rows = method_rows(results, query.frames, PrecedentWindows(args.corpus))
    if not rows:
        return 1

    figure = _draw_figure(live, query, rows, where, args.include_own_match)
    output = args.out or default_output(args.match, args.period, args.at)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=FIGURE_DPI)
    for method, panels in rows:
        print(f"{method}: " + ", ".join(panel.window.situation.id for panel in panels))

    print(f"saved {output}")
    return 0
