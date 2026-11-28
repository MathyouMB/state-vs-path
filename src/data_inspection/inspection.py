"""Shared result model and helpers for raw-dataset inspection (rendering lives in view.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LFS_POINTER_MAX_BYTES = 1024
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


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

    if not path.is_file() or path.stat().st_size > LFS_POINTER_MAX_BYTES:
        return False
    with path.open("rb") as handle:
        return handle.read(len(LFS_POINTER_PREFIX)).startswith(LFS_POINTER_PREFIX)


def lfs_object_size(pointer: Path) -> str:
    """The payload size in bytes that a Git LFS pointer file declares (its last line)."""

    return pointer.read_text().splitlines()[-1].split()[-1]
