"""Shared result model and helpers for raw-dataset inspection (rendering lives in view.py)."""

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

