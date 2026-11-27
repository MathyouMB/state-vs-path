#!/usr/bin/env python3
"""PFF end-to-end demo: top 3 per distance for a query from one match; save a PNG.

The same pipeline as ``compare_idsse.py``, on PFF World Cup 2022 data:

    1. load       PFF tracking + events -> MetricaMatch at 25 Hz   (dataset_loaders.pff)
    2. segment    events + tracking -> possessions                 (segmentation)
    3. extract    possessions -> 5 s situations                    (segmentation)
    4. orient     possessing team attacks +x                       (pitch_orientation)
    5. select     query from the query match, corpus from the corpus match
    6. retrieve   ball-only, multi-agent and interaction-aware DTW, top 3 each
    7. visualize  query + one row per method -> PNG

Query: ``--query-id`` if given, else the first query-match situation by id with at
least 2 s of continuation. Corpus: corpus-match situations with at least 2 s of
continuation. Query and corpus always come from different matches.

This shows the PFF loader working end to end. It makes no claim that any method
predicts better.

Usage:
    uv run python -B scripts/demo_retrievals/compare_pff.py
    uv run python -B scripts/demo_retrievals/compare_pff.py --list
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the shared demos

import compare_retrieval as compare
import demo_retrieval as demo
from dataset_loaders.metrica import MetricaMatch
from dataset_loaders.pff import list_matches, load_match
from segmentation.possessions import SituationWindow
from visualization.pitch import PanelSpec, comparison_figure

ROOT = Path(__file__).resolve().parents[2]
PFF_DIR = ROOT / "data" / "raw" / "pff-world-cup-2022"
DEFAULT_OUTPUT = ROOT / "outputs" / "demo_retrievals" / "compare_pff.png"
QUERY_MATCH, CORPUS_MATCH = "10505", "3815"  # England v Senegal; United States v Wales


@dataclass(frozen=True)
class Summary:
    query: str
    query_match: str
    corpus_match: str
    corpus_size: int
    results: dict[str, list[tuple[str, float]]]
    seconds: dict[str, float]
    output: Path


def _select(
    windows: dict[str, list[SituationWindow]],
    query_match: str,
    corpus_match: str,
    query_id: str | None,
) -> tuple[SituationWindow, list[SituationWindow]]:
    candidates = windows[query_match]
    if query_id is None:
        query = next(w for w in candidates if demo.has_continuation(w))
    else:
        found = [w for w in candidates if w.situation.id == query_id]
        if not found:
            raise SystemExit(
                f"--query-id {query_id!r} is not a {query_match} situation "
                f"(e.g. {candidates[0].situation.id})"
            )
        query = found[0]
    corpus = [w for w in windows[corpus_match] if demo.has_continuation(w)]
    return query, corpus


def run(
    pff_dir: Path = PFF_DIR,
    output: Path = DEFAULT_OUTPUT,
    query_match: str = QUERY_MATCH,
    corpus_match: str = CORPUS_MATCH,
    query_id: str | None = None,
) -> Summary:
    if query_match == corpus_match:
        raise SystemExit("query and corpus must come from different matches")
    matches: dict[str, MetricaMatch] = {
        match_id: load_match(pff_dir, match_id) for match_id in (query_match, corpus_match)
    }
    windows = demo.orient(matches, demo.extract(demo.segment(matches)))
    query, corpus = _select(windows, query_match, corpus_match, query_id)
    teams = {
        (w.situation.match_id, w.situation.id): w.segment.possession.team_id
        for w in [query, *corpus]
    }
    by_key = {(w.situation.match_id, w.situation.id): w for w in corpus}

    results: dict[str, list[tuple[str, float]]] = {}
    seconds: dict[str, float] = {}
    rows: list[tuple[str, list[PanelSpec]]] = []
    for method, fn in compare.distances(teams).items():
        start = time.perf_counter()
        found = demo.retrieve(query, corpus, fn)
        seconds[method] = time.perf_counter() - start
        results[method] = [(r.situation.id, r.distance) for r in found]
        rows.append(
            (
                method,
                [
                    PanelSpec(
                        by_key[(r.situation.match_id, r.situation.id)],
                        f"{method} #{rank}",
                        r.distance,
                        compare.SCORE_FORMATS[method],
                    )
                    for rank, r in enumerate(found, 1)
                ],
            )
        )

    fig = comparison_figure(
        PanelSpec(query, "Query (shared by all methods)"),
        rows,
        title=(
            f"PFF: query from {query_match}, {len(corpus)} candidates from {corpus_match}; "
            "team in possession attacks →. Scores are not comparable across rows."
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    return Summary(
        query=query.situation.id,
        query_match=query_match,
        corpus_match=corpus_match,
        corpus_size=len(corpus),
        results=results,
        seconds=seconds,
        output=output,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG path")
    parser.add_argument("--pff-dir", type=Path, default=PFF_DIR, help="PFF data dir")
    parser.add_argument("--query-match", default=QUERY_MATCH, help="PFF game id for the query")
    parser.add_argument("--corpus-match", default=CORPUS_MATCH, help="PFF game id for the corpus")
    parser.add_argument("--query-id", help="situation id in the query match")
    parser.add_argument("--list", action="store_true", help="list available game ids and exit")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(list_matches(args.pff_dir)))
        return 0
    summary = run(args.pff_dir, args.output, args.query_match, args.corpus_match, args.query_id)
    print(f"Query:  {summary.query}")
    print(f"Corpus: {summary.corpus_size} {summary.corpus_match} situations")
    for method in compare.METHODS:
        print(f"\n{method}  ({summary.seconds[method]:.2f} s)")
        for rank, (sid, dist) in enumerate(summary.results[method], 1):
            print(f"  #{rank}  {sid}  {compare.SCORE_FORMATS[method].format(dist)}")
    print(f"\nSaved:  {summary.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
