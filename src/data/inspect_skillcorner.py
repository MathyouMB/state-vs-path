"""Inspect one SkillCorner match without loading the full JSONL file."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .inspection import InspectionResult, is_lfs_pointer
from .view import format_result


def _read_json_lines(path: Path, limit: int = 3) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            # Skip empty pre-match video frames and retain a bounded sample of
            # meaningful match frames.
            if record.get("period") is not None and record.get("player_data"):
                records.append(record)
            if len(records) >= limit:
                break
    return records


def inspect(root: Path) -> InspectionResult:
    match_dir = sorted(path for path in (root / "data" / "matches").iterdir() if path.is_dir())[0]
    match_id = match_dir.name
    tracking_file = match_dir / f"{match_id}_tracking_extrapolated.jsonl"
    metadata_file = match_dir / f"{match_id}_match.json"
    event_file = match_dir / f"{match_id}_dynamic_events.csv"

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    home_id = metadata["home_team"]["id"]
    away_id = metadata["away_team"]["id"]
    active_players = [
        player for player in metadata["players"] if player.get("playing_time", {}).get("total")
    ]
    home_count = sum(player.get("team_id") == home_id for player in active_players)
    away_count = sum(player.get("team_id") == away_id for player in active_players)
    with event_file.open(newline="", encoding="utf-8-sig") as handle:
        event = next(csv.DictReader(handle))

    pointer = is_lfs_pointer(tracking_file)
    records = [] if pointer else _read_json_lines(tracking_file)
    example = records[0] if records else None
    if example:
        example = {
            "frame": example.get("frame"),
            "timestamp": example.get("timestamp"),
            "period": example.get("period"),
            "players": (example.get("player_data") or [])[:3],
            "ball": example.get("ball_data"),
        }

    status = "blocked: tracking payload is a Git LFS pointer" if pointer else "loaded"
    frames = (
        "0 tracking frames loaded (pointer detected)"
        if pointer
        else f"loaded {len(records)} frames"
    )
    notes = [
        "Broadcast tracking may omit off-camera players; extrapolated observations are distinguished from detections.",
        "Player identity is documented as approximately 97% accurate.",
    ]
    if pointer:
        notes.insert(
            0,
            f"The 133-byte file points to an {tracking_file.read_text().splitlines()[-1].split()[-1]}-byte LFS object that is not materialized locally.",
        )

    return InspectionResult(
        dataset="SkillCorner",
        status=status,
        match=f"{metadata['home_team']['name']} vs {metadata['away_team']['name']} ({match_id})",
        tracking_file=str(tracking_file),
        sampling_rate="10 Hz (repository documentation and frame-based event data)",
        frames=frames,
        match_id="metadata id and directory/file name",
        frame_number="frame field in JSONL",
        clock="timestamp plus period fields",
        player_id="player_id in frames; joins metadata players.id",
        team="resolved from metadata players.team_id; possession also has home/away group",
        player_position="x/y metres in player_data",
        ball_position="ball_data x/y/z metres with is_detected",
        velocity="not provided in raw tracking; derive later only if needed",
        pitch=f"center-origin metric coordinates; x along length, y along width; {metadata['pitch_length']} x {metadata['pitch_width']} m",
        attacking_direction=f"metadata home_team_side by period: {metadata['home_team_side']}",
        visibility="player and ball is_detected distinguishes visible detections from extrapolation; players may be absent off-camera",
        events=(
            "dynamic events and phases of play available; dynamic events carry match_id, period, "
            f"frame_start/end and time_start/end (first: {event['event_type']} at frame {event['frame_start']})"
        ),
        home_players=f"{home_count} players with playing time in metadata",
        away_players=f"{away_count} players with playing time in metadata",
        example_frame=example,
        notes=notes,
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/skillcorner"))))


if __name__ == "__main__":
    main()
