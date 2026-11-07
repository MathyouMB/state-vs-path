"""Inspect the small SoccerTrack bounding-box demo bundled with its code repo."""

from __future__ import annotations

import csv
from pathlib import Path

from .inspection import InspectionResult
from .view import format_result


def _value(text: str) -> int | float | None:
    if not text:
        return None
    number = float(text)
    return int(number) if number.is_integer() else round(number, 3)


def inspect(root: Path) -> InspectionResult:
    sample = root / "notebooks" / "01_get_started" / "soccertrack_sample.csv"
    with sample.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.reader(handle)
        team_ids = next(rows)[1:]
        player_ids = next(rows)[1:]
        attributes = next(rows)[1:]
        next(rows)  # The index label row.
        values = next(rows)

    entities: dict[str, dict[str, int | float | None]] = {}
    for index in range(0, len(attributes), 4):
        key = f"team={team_ids[index]},player={player_ids[index]}"
        entities[key] = {
            attributes[index + offset]: _value(values[1 + index + offset]) for offset in range(4)
        }
    observed = {
        key: value
        for key, value in entities.items()
        if any(item is not None for item in value.values())
    }
    home = {key: value for key, value in observed.items() if key.startswith("team=0,")}
    away = {key: value for key, value in observed.items() if key.startswith("team=1,")}
    ball = next((value for key, value in observed.items() if key.startswith("team=3,")), None)

    return InspectionResult(
        dataset="SoccerTrack",
        status="sample-only: repository does not contain the downloadable match corpus",
        match="unidentified bounding-box demo",
        tracking_file=str(sample),
        sampling_rate="30 video FPS documented for wide/top-view corpus; CSV has one row per frame",
        frames=f"loaded frame {values[0]} only",
        match_id="not present",
        frame_number="CSV row index named frame",
        clock="not present in bounding-box sample",
        player_id="PlayerID header level (1–11 per team in sample)",
        team="TeamID header level (0, 1; ball uses team 3/player 0)",
        player_position="not pitch x/y: bb_left, bb_top, bb_width, bb_height in image pixels",
        ball_position="ball bounding box in pixels when observed; no pitch x/y in this sample",
        velocity="not provided",
        pitch="no pitch dimensions/coordinate transform stored with sample; source pixels depend on camera/video",
        attacking_direction="not present",
        visibility="missing bounding boxes are empty/NaN; no explicit visibility flag",
        events="not present",
        home_players=f"{len(home)} observed boxes in example",
        away_players=f"{len(away)} observed boxes in example",
        example_frame={
            "frame": int(values[0]),
            "home_first": next(iter(home.items()), None),
            "away_first": next(iter(away.items()), None),
            "ball": ball,
        },
        notes=[
            "This clone is the tracking-algorithm repository and tiny demo media, not the separately hosted SoccerTrack dataset.",
            "The full project documents 30 FPS video detections and separate 10 Hz GNSS; these are different modalities and clocks.",
        ],
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/soccertrack"))))


if __name__ == "__main__":
    main()
