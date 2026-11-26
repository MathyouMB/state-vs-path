#!/usr/bin/env python3
"""Compare ball-only, multi-agent and interaction-aware retrieval for one query; save a PNG.

Reuses the stages of demo_retrieval.py (load, segment, extract, orient, select), so
every method sees the same oriented Game 1 query and the same Game 2 corpus. Each
distance function then retrieves its own top 3 with BruteForceRetriever.

This illustrates how the representation changes nearest-neighbour rankings. It
makes no claim that any method is better at predicting what happens next.

Usage:
    uv run python -B scripts/compare_retrieval.py
    uv run python -B scripts/compare_retrieval.py --query-id Sample_Game_1-P2-0210-prefix5s
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import demo_retrieval as demo
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from visualization.pitch import PanelSpec, comparison_figure

DEFAULT_OUTPUT = demo.ROOT / "outputs" / "compare_retrieval.png"
METHODS = ("Ball-only", "Multi-agent", "Interaction-aware")
SCORE_FORMATS = {
    "Ball-only": "DTW {:.2f} m/frame",
    "Multi-agent": "score {:.4f}",
    "Interaction-aware": "score {:.4f}",
}


def distances(teams: dict[tuple[str, str], str]) -> dict[str, DistanceFunction]:
    return {
        "Ball-only": BallDTWDistance(),
        "Multi-agent": MultiAgentDistance(teams),
        "Interaction-aware": InteractionAwareDistance(teams),
    }


def run(
    games_dir: Path = demo.GAMES_DIR, output: Path = DEFAULT_OUTPUT, query_id: str | None = None
) -> dict:
    matches = demo.load(games_dir)
    windows = demo.orient(matches, demo.extract(demo.segment(matches)))
    query, corpus = demo.select(windows, query_id)
    teams = {
        (w.situation.match_id, w.situation.id): w.segment.possession.team_id
        for w in [query, *corpus]
    }
    by_key = {(w.situation.match_id, w.situation.id): w for w in corpus}

    results, seconds, rows = {}, {}, []
    for method, fn in distances(teams).items():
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
                        SCORE_FORMATS[method],
                    )
                    for rank, r in enumerate(found, 1)
                ],
            )
        )

    fig = comparison_figure(
        PanelSpec(query, "Query (shared by all methods)"),
        rows,
        title=(
            f"Same query, same {len(corpus)} {demo.CORPUS_GAME} candidates, three "
            "representations — team in possession attacks →. Scores are not comparable "
            "across rows."
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    return {
        "query": query.situation.id,
        "corpus_size": len(corpus),
        "results": results,
        "seconds": seconds,
        "output": output,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG path")
    parser.add_argument("--games-dir", type=Path, default=demo.GAMES_DIR, help="Metrica data dir")
    parser.add_argument("--query-id", help=f"{demo.QUERY_GAME} situation id to query")
    args = parser.parse_args(argv)

    summary = run(args.games_dir, args.output, args.query_id)
    print(f"Query:  {summary['query']}")
    print(f"Corpus: {summary['corpus_size']} {demo.CORPUS_GAME} situations")
    for method in METHODS:
        print(f"\n{method}  ({summary['seconds'][method]:.2f} s)")
        for rank, (sid, dist) in enumerate(summary["results"][method], 1):
            print(f"  #{rank}  {sid}  {SCORE_FORMATS[method].format(dist)}")
    print(f"\nSaved:  {summary['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
