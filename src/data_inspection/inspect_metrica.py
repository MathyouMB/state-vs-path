"""Inspect a bounded sample of Metrica's legacy CSV data."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from .inspection import InspectionResult
from .view import format_result

_LEADING_COLUMNS = 3  # Period, Frame, Time [s]


def _number(value: str) -> int | float | None:
    if not value or value.lower() == "nan":
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


def _read_team(path: Path, limit: int = 3) -> tuple[str, list[str], list[dict[str, Any]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.reader(handle)
        team_header = next(rows)
        player_header = next(rows)
        next(rows)  # Human-readable column names.
        frames = [next(rows) for _ in range(limit)]

    team = next((value for value in team_header[_LEADING_COLUMNS:] if value), path.stem)
    player_ids = [
        player_header[index]
        for index in range(_LEADING_COLUMNS, len(player_header) - 2, 2)
        if player_header[index]
    ]
    parsed: list[dict[str, Any]] = []
    for row in frames:
        players: dict[str, tuple[int | float | None, int | float | None]] = {}
        for offset, player_id in enumerate(player_ids):
            column = _LEADING_COLUMNS + 2 * offset
            players[player_id] = (_number(row[column]), _number(row[column + 1]))
        parsed.append(
            {
                "period": int(row[0]),
                "frame": int(row[1]),
                "time_s": float(row[2]),
                "players": players,
                "ball": (_number(row[-2]), _number(row[-1])),
            }
        )
    return team, player_ids, parsed


def inspect(root: Path) -> InspectionResult:
    game = root / "data" / "Sample_Game_1"
    home_file = game / "Sample_Game_1_RawTrackingData_Home_Team.csv"
    away_file = game / "Sample_Game_1_RawTrackingData_Away_Team.csv"
    event_file = game / "Sample_Game_1_RawEventsData.csv"

    home_team, home_ids, home = _read_team(home_file)
    away_team, away_ids, away = _read_team(away_file)
    delta = home[1]["time_s"] - home[0]["time_s"]
    rate = round(1.0 / delta) if not math.isclose(delta, 0.0) else None

    with event_file.open(newline="", encoding="utf-8-sig") as handle:
        event = next(csv.DictReader(handle))

    example = {
        "period": home[0]["period"],
        "frame": home[0]["frame"],
        "time_s": home[0]["time_s"],
        "home": dict(list(home[0]["players"].items())[:3]),
        "away": dict(list(away[0]["players"].items())[:3]),
        "ball": home[0]["ball"],
    }
    return InspectionResult(
        dataset="Metrica",
        status="loaded",
        match="Sample_Game_1",
        tracking_file=str(home_file),
        sampling_rate=f"{rate} Hz (derived from 0.04 s frame spacing)",
        frames=f"loaded frames {home[0]['frame']}–{home[-1]['frame']} from each team file",
        match_id="not embedded; inferred from directory/file name",
        frame_number="Frame column (period-specific sample starts at 1)",
        clock="Period plus Time [s]",
        player_id="anonymized Player<number> columns",
        team=f"implicit in separate {home_team}/{away_team} files",
        player_position="paired x/y columns per player",
        ball_position="final Ball x/y pair in both team files",
        velocity="not provided",
        pitch="normalized [0,1] x [0,1], origin top-left; documented pitch 105 x 68 m",
        attacking_direction="not explicitly encoded in the legacy tracking rows",
        visibility="missing/substitute observations are NaN",
        events=(
            "yes; synchronized by Period, Start/End Frame, and Start/End Time [s] "
            f"(first event: {event['Team']} {event['Type']}/{event['Subtype']})"
        ),
        home_players=f"{len(home_ids)} columns ({sum(p != (None, None) for p in home[0]['players'].values())} observed in example)",
        away_players=f"{len(away_ids)} columns ({sum(p != (None, None) for p in away[0]['players'].values())} observed in example)",
        example_frame=example,
        notes=[
            "Game 3 uses a different FIFA EPTS/XML+JSON format; this inspector intentionally validates the simpler legacy Game 1 CSV sample.",
            "Coordinates must eventually be scaled and axis conventions reconciled, but no normalization is performed here.",
        ],
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/metrica"))))


if __name__ == "__main__":
    main()
