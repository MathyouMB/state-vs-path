#!/usr/bin/env python3
"""Segment Metrica Sample Games 1 and 2 into possessions and 5 s situations; print stats."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from dataset_loaders.metrica import load_match
from segmentation.possessions import PREFIX_SECONDS, extract_situations, segment_possessions
from soccer_situation_domain.tracking import FRAME_SECONDS

GAMES_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "metrica" / "data"
GAMES = ("Sample_Game_1", "Sample_Game_2")


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{k} {v}" for k, v in counter.most_common()) or "none"


def main() -> int:
    prefix_frames = round(PREFIX_SECONDS / FRAME_SECONDS)
    print(
        f"Situation = first {PREFIX_SECONDS:g} s ({prefix_frames} frames @ 25 Hz) of a possession\n"
    )
    rows: list[tuple[str, int, int, int]] = []
    for game in GAMES:
        match = load_match(GAMES_DIR / game)
        segments = segment_possessions(match)
        extraction = extract_situations(segments)
        eligible = sum(len(s.possession.tracking.timestamps) >= prefix_frames for s in segments)
        rows.append((game, len(segments), eligible, len(extraction.windows)))

        print(f"== {game}")
        print(f"  possessions        {len(segments)}")
        print(f"  eligible (>= {PREFIX_SECONDS:g}s)  {eligible}")
        print(f"  valid situations   {len(extraction.windows)}")
        print(f"  rejected           {_counts(extraction.rejections)}")
        print(f"  start reasons      {_counts(Counter(s.start_reason for s in segments))}")
        print(f"  end reasons        {_counts(Counter(s.end_reason for s in segments))}")
        print()

    print(f"{'Game':<15} {'Possessions':>11} {'Eligible':>9} {'Valid 5s':>9}")
    for game, total, eligible, valid in rows:
        print(f"{game:<15} {total:>11} {eligible:>9} {valid:>9}")
    total = sum(r[1] for r in rows)
    eligible = sum(r[2] for r in rows)
    valid = sum(r[3] for r in rows)
    print(f"{'Total':<15} {total:>11} {eligible:>9} {valid:>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
