"""Shared result and formatting helpers for raw-dataset inspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class InspectionResult:
    """A descriptive result, deliberately not a canonical tracking schema."""

    dataset: str
    status: str
    match: str
    tracking_file: str
    sampling_rate: str
    frames: str
    match_id: str
    frame_number: str
    clock: str
    player_id: str
    team: str
    player_position: str
    ball_position: str
    velocity: str
    pitch: str
    attacking_direction: str
    visibility: str
    events: str
    home_players: str = "unknown"
    away_players: str = "unknown"
    example_frame: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)


def is_lfs_pointer(path: Path) -> bool:
    """Return True when *path* is a Git LFS pointer rather than its payload."""

    if not path.is_file() or path.stat().st_size > 1024:
        return False
    with path.open("rb") as handle:
        return handle.read(200).startswith(b"version https://git-lfs.github.com/spec/v1")


def format_result(result: InspectionResult) -> str:
    """Render an inspection as concise terminal output."""

    rows = [
        ("Dataset", result.dataset),
        ("Status", result.status),
        ("Match", result.match),
        ("Tracking file", result.tracking_file),
        ("Sampling rate", result.sampling_rate),
        ("Frames", result.frames),
        ("Match ID", result.match_id),
        ("Frame number", result.frame_number),
        ("Timestamp / clock", result.clock),
        ("Home players", result.home_players),
        ("Away players", result.away_players),
        ("Player / track ID", result.player_id),
        ("Team", result.team),
        ("Player position", result.player_position),
        ("Ball position", result.ball_position),
        ("Velocity", result.velocity),
        ("Pitch / coordinates", result.pitch),
        ("Attacking direction", result.attacking_direction),
        ("Visibility / missing", result.visibility),
        ("Events", result.events),
    ]
    lines = [f"{label}: {value}" for label, value in rows]
    if result.example_frame is not None:
        lines.append(f"Example frame: {result.example_frame}")
    if result.notes:
        lines.append("Notes:")
        lines.extend(f"  - {note}" for note in result.notes)
    return "\n".join(lines)

