#!/usr/bin/env python3
"""End-to-end demo: retrieve the 3 Game 2 situations closest to a Game 1 query; save a PNG.

Pipeline stages (each a function below, run in order by `run`):

    1. load       Metrica CSVs -> Match                         (dataset_loaders)
    2. segment    events + tracking -> possessions              (segmentation)
    3. extract    possessions -> 5 s situations + continuation  (segmentation)
    4. orient     rotate so the possessing team attacks +x      (pitch_orientation)
    5. select     query from Game 1, corpus from Game 2
    6. retrieve   ball DTW + brute-force top 3                  (distance / retrieval)
    7. visualize  4-panel pitch figure -> PNG                   (visualization)

Choices (all deterministic):
- Query: --query-id if given, else the first Game 1 situation by id with
  >= MIN_CONTINUATION_S of continuation.
- Corpus: Game 2 situations with >= MIN_CONTINUATION_S of continuation, so each
  neighbour has a visible "what happened next". Continuations only decide
  eligibility for display; DTW sees the 5 s prefixes only.
- Query and corpus come from different matches.

Usage:
    uv run python -B scripts/demo_retrieval.py
    uv run python -B scripts/demo_retrieval.py --query-id Sample_Game_1-P2-0210-prefix5s
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dataset_loaders.metrica import load_match
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from nearest_neighbor_retrieval_algorithms.base import SearchResult
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from pitch_orientation.attacking_direction import infer_attacking_directions, normalize_window
from segmentation.possessions import (
    PossessionSegment,
    SituationWindow,
    extract_situations,
    segment_possessions,
)
from soccer_situation_domain.match import Match
from soccer_situation_domain.tracking import FRAME_SECONDS
from visualization.pitch import PanelSpec, retrieval_figure

ROOT = Path(__file__).resolve().parents[1]
GAMES_DIR = ROOT / "data" / "raw" / "metrica" / "data"
DEFAULT_OUTPUT = ROOT / "outputs" / "demo_retrieval.png"
QUERY_GAME, CORPUS_GAME = "Sample_Game_1", "Sample_Game_2"
GAMES = (QUERY_GAME, CORPUS_GAME)
MIN_CONTINUATION_S = 2.0
K = 3
N_STAGES = 7


# --- progress -----------------------------------------------------------------------


@contextmanager
def stage(number: int, name: str) -> Iterator[list[str]]:
    """Print '[n/7] name ... detail (time)'; the body appends detail strings."""

    detail: list[str] = []
    start = time.perf_counter()
    yield detail
    elapsed = time.perf_counter() - start
    print(f"[{number}/{N_STAGES}] {name:<10} {'; '.join(detail)}  ({elapsed:.1f}s)")


# --- stages ---------------------------------------------------------------------------


def load(games_dir: Path) -> dict[str, Match]:
    return {game: load_match(games_dir / game) for game in GAMES}


def segment(matches: dict[str, Match]) -> dict[str, list[PossessionSegment]]:
    return {game: segment_possessions(match) for game, match in matches.items()}


def extract(segments: dict[str, list[PossessionSegment]]) -> dict[str, list[SituationWindow]]:
    return {game: list(extract_situations(segs).windows) for game, segs in segments.items()}


def orient(
    matches: dict[str, Match], windows: dict[str, list[SituationWindow]]
) -> dict[str, list[SituationWindow]]:
    oriented = {}
    for game, game_windows in windows.items():
        directions = infer_attacking_directions(matches[game].tracking)
        normalized = (normalize_window(w, directions) for w in game_windows)
        oriented[game] = sorted(normalized, key=lambda w: w.situation.id)
    return oriented


def has_continuation(window: SituationWindow, seconds: float = MIN_CONTINUATION_S) -> bool:
    return len(window.continuation.timestamps) * FRAME_SECONDS >= seconds


def select_query(windows: list[SituationWindow], query_id: str | None) -> SituationWindow:
    if query_id is None:
        return next(w for w in windows if has_continuation(w))
    for w in windows:
        if w.situation.id == query_id:
            return w
    raise SystemExit(
        f"--query-id {query_id!r} is not a valid {QUERY_GAME} situation "
        f"(e.g. {windows[0].situation.id})"
    )


def select(
    windows: dict[str, list[SituationWindow]], query_id: str | None
) -> tuple[SituationWindow, list[SituationWindow]]:
    query = select_query(windows[QUERY_GAME], query_id)
    corpus = [w for w in windows[CORPUS_GAME] if has_continuation(w)]
    return query, corpus


def retrieve(
    query: SituationWindow, corpus: list[SituationWindow], distance: DistanceFunction
) -> list[SearchResult]:
    return BruteForceRetriever().search(
        query.situation, [w.situation for w in corpus], distance, k=K
    )


def visualize(
    query: SituationWindow,
    corpus: list[SituationWindow],
    results: list[SearchResult],
    distance: BallDTWDistance,
    output: Path,
) -> Path:
    by_key = {(w.situation.match_id, w.situation.id): w for w in corpus}
    neighbours = [
        PanelSpec(by_key[(r.situation.match_id, r.situation.id)], f"#{rank}", r.distance)
        for rank, r in enumerate(results, 1)
    ]
    fig = retrieval_figure(
        PanelSpec(query, "Query"),
        neighbours,
        title=(
            f"Ball-trajectory DTW retrieval: {QUERY_GAME} query vs {len(corpus)} "
            f"{CORPUS_GAME} situations (window {distance.window} frames) — "
            "team in possession attacks →"
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    return output


# --- pipeline ---------------------------------------------------------------------------


def run(
    games_dir: Path = GAMES_DIR, output: Path = DEFAULT_OUTPUT, query_id: str | None = None
) -> dict:
    with stage(1, "load") as log:
        matches = load(games_dir)
        log += [f"{g}: {len(m.events)} events" for g, m in matches.items()]

    with stage(2, "segment") as log:
        segments = segment(matches)
        log += [f"{g}: {len(s)} possessions" for g, s in segments.items()]

    with stage(3, "extract") as log:
        windows = extract(segments)
        log += [f"{g}: {len(w)} valid 5 s situations" for g, w in windows.items()]

    with stage(4, "orient") as log:
        windows = orient(matches, windows)
        log.append("possessing team attacks +x in every situation")

    with stage(5, "select") as log:
        query, corpus = select(windows, query_id)
        log += [f"query {query.situation.id}", f"corpus {len(corpus)} {CORPUS_GAME} situations"]

    with stage(6, "retrieve") as log:
        distance = BallDTWDistance()
        results = retrieve(query, corpus, distance)
        log.append(f"ball DTW (window {distance.window}) over {len(corpus)} candidates, top {K}")

    with stage(7, "visualize") as log:
        saved = visualize(query, corpus, results, distance, output)
        log.append(f"wrote {saved.name}")

    return {
        "query": query.situation.id,
        "neighbours": [(r.situation.id, r.distance) for r in results],
        "corpus_size": len(corpus),
        "output": saved,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG path")
    parser.add_argument("--games-dir", type=Path, default=GAMES_DIR, help="Metrica data dir")
    parser.add_argument(
        "--query-id",
        help=f"{QUERY_GAME} situation id to query (default: first with >= "
        f"{MIN_CONTINUATION_S:g} s continuation)",
    )
    args = parser.parse_args(argv)

    summary = run(args.games_dir, args.output, args.query_id)
    print()
    print(f"Query:  {summary['query']}")
    print(f"Corpus: {summary['corpus_size']} {CORPUS_GAME} situations")
    for rank, (sid, dist) in enumerate(summary["neighbours"], 1):
        print(f"  #{rank}  {sid}  DTW {dist:.3f} m/frame")
    print(f"Saved:  {summary['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
