#!/usr/bin/env python3
"""End-to-end demo: retrieve the 3 Game 2 situations closest to a Game 1 query; save a PNG.

Pipeline: load Metrica -> segment possessions -> 5 s situations -> ball DTW ->
brute-force top 3 -> 4-panel pitch figure.

Choices (all deterministic):
- Query: the first Game 1 situation by id with >= MIN_CONTINUATION_S of continuation.
- Corpus: Game 2 situations with >= MIN_CONTINUATION_S of continuation, so each
  neighbour has a visible "what happened next". Continuations only decide
  eligibility for display; DTW sees the 5 s prefixes only.
- Query and corpus come from different matches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_loaders.metrica import FRAME_SECONDS, load_match
from distance_similarity_functions.ball_dtw import BallDTWDistance
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from segmentation.possessions import SituationWindow, extract_situations, segment_possessions
from visualization.pitch import PanelSpec, retrieval_figure

ROOT = Path(__file__).resolve().parents[1]
GAMES_DIR = ROOT / "data" / "raw" / "metrica" / "data"
DEFAULT_OUTPUT = ROOT / "outputs" / "demo_retrieval.png"
QUERY_GAME, CORPUS_GAME = "Sample_Game_1", "Sample_Game_2"
MIN_CONTINUATION_S = 2.0
K = 3


def situation_windows(game: str, games_dir: Path) -> list[SituationWindow]:
    windows = extract_situations(segment_possessions(load_match(games_dir / game))).windows
    return sorted(windows, key=lambda w: w.situation.id)


def has_continuation(window: SituationWindow, seconds: float = MIN_CONTINUATION_S) -> bool:
    return len(window.continuation.timestamps) * FRAME_SECONDS >= seconds


def run(games_dir: Path = GAMES_DIR, output: Path = DEFAULT_OUTPUT) -> dict:
    query_window = next(w for w in situation_windows(QUERY_GAME, games_dir) if has_continuation(w))
    corpus_windows = [w for w in situation_windows(CORPUS_GAME, games_dir) if has_continuation(w)]
    by_key = {(w.situation.match_id, w.situation.id): w for w in corpus_windows}

    distance = BallDTWDistance()
    results = BruteForceRetriever().search(
        query_window.situation, [w.situation for w in corpus_windows], distance, k=K
    )

    neighbours = [
        PanelSpec(by_key[(r.situation.match_id, r.situation.id)], f"#{rank}", r.distance)
        for rank, r in enumerate(results, 1)
    ]
    fig = retrieval_figure(
        PanelSpec(query_window, "Query"),
        neighbours,
        title=(
            f"Ball-trajectory DTW retrieval: {QUERY_GAME} query vs {len(corpus_windows)} "
            f"{CORPUS_GAME} situations (window {distance.window} frames)"
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)

    return {
        "query": query_window.situation.id,
        "neighbours": [(r.situation.id, r.distance) for r in results],
        "corpus_size": len(corpus_windows),
        "output": output,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG path")
    parser.add_argument("--games-dir", type=Path, default=GAMES_DIR, help="Metrica data dir")
    args = parser.parse_args(argv)

    summary = run(args.games_dir, args.output)
    print(f"Query:  {summary['query']}")
    print(f"Corpus: {summary['corpus_size']} {CORPUS_GAME} situations")
    for rank, (sid, dist) in enumerate(summary["neighbours"], 1):
        print(f"  #{rank}  {sid}  DTW {dist:.3f} m/frame")
    print(f"Saved:  {summary['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
