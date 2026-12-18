"""Write and read the prepared corpus: every dataset's matches, on disk in one format.

``stratalign prepare`` loads every match through its dataset's loader and writes it here
(``corpus_preparation``). Everything after that reads the prepared copy, which is
faster than parsing the raw files and needs no provider code.

Layout (one folder per match)::

    <corpus>/<dataset>/<match_id>/match.json     what the match is, and its events
    <corpus>/<dataset>/<match_id>/tracking.npz   per-period arrays

``match.json`` is plain, readable JSON::

    {
      "schema_version": 1,
      "dataset": "metrica",
      "match_id": "Sample_Game_1",
      "frame_rate_hz": 25,
      "periods": [1, 2],
      "events": [
        {"team": "Home", "type": "SET PIECE", "period": 1, "start_frame": 1, "end_frame": null},
        ...
      ]
    }

``tracking.npz`` holds, for each period ``p``, the arrays of ``TrackingSequence`` plus the
frame numbers, under the keys ``p{p}_timestamps``, ``p{p}_ball``, ``p{p}_home_players``,
``p{p}_away_players`` and ``p{p}_frames``. They are stored exactly as the loader returned
them (float64, NaN where not tracked), so a prepared match equals the loaded one.

The data is already normalised as the loaders deliver it (``soccer_situation_domain.match``):
metres from the centre spot, y up, 25 Hz. Attacking direction is left as recorded, because
orienting a situation depends on which team has the ball.

``match.json`` is written last, so a folder without it is an unfinished write and is ignored.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from match_ports import MatchStore
from soccer_situation_domain import (
    FRAME_RATE_HZ,
    EventType,
    Match,
    MatchEvent,
    TrackingSequence,
    freeze,
)

SCHEMA_VERSION = 1
MATCH_FILE = "match.json"
TRACKING_FILE = "tracking.npz"
_ARRAYS = ("timestamps", "ball", "home_players", "away_players")


class PreparedMatchError(ValueError):
    """A prepared match folder is incomplete or was written by another schema version."""


@dataclass(frozen=True)
class PreparedMatch:
    """Where one prepared match is, without loading it."""

    dataset: str
    match_id: str
    path: Path

    def load(self) -> Match:
        return read_match(self.path)


def match_dir(corpus_dir: Path, dataset: str, match_id: str) -> Path:
    return Path(corpus_dir) / dataset / match_id


def is_prepared(corpus_dir: Path, dataset: str, match_id: str) -> bool:
    return (match_dir(corpus_dir, dataset, match_id) / MATCH_FILE).is_file()


def _event_json(event: MatchEvent) -> dict[str, Any]:
    return {
        "team": event.team,
        "type": event.type.value,
        "period": event.period,
        "start_frame": event.start_frame,
        "end_frame": event.end_frame,
    }


def _event_from_json(event: dict[str, Any]) -> MatchEvent:
    return MatchEvent(
        team=event["team"],
        type=EventType(event["type"]),
        period=event["period"],
        start_frame=event["start_frame"],
        end_frame=event["end_frame"],
    )


def write_match(match: Match, dataset: str, corpus_dir: Path) -> Path:
    """Save one match under ``<corpus_dir>/<dataset>/<match_id>/``; returns that folder."""

    folder = match_dir(corpus_dir, dataset, match.match_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MATCH_FILE).unlink(missing_ok=True)  # marks the folder unfinished until done

    periods = sorted(match.tracking)
    arrays: dict[str, np.ndarray] = {}
    for period in periods:
        sequence = match.tracking[period]
        for name in _ARRAYS:
            arrays[f"p{period}_{name}"] = getattr(sequence, name)
        arrays[f"p{period}_frames"] = match.frames[period]

    np.savez(folder / TRACKING_FILE, allow_pickle=False, **arrays)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "match_id": match.match_id,
        "frame_rate_hz": FRAME_RATE_HZ,
        "periods": periods,
        "events": [_event_json(event) for event in match.events],
    }
    (folder / MATCH_FILE).write_text(json.dumps(meta, indent=1) + "\n")

    return folder


def _read_meta(folder: Path) -> dict[str, Any]:
    path = folder / MATCH_FILE
    if not path.is_file():
        raise PreparedMatchError(f"{folder}: no {MATCH_FILE} (not prepared, or unfinished)")

    meta: dict[str, Any] = json.loads(path.read_text())
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise PreparedMatchError(
            f"{folder}: schema version {meta.get('schema_version')!r}, expected "
            f"{SCHEMA_VERSION}; run `stratalign prepare --overwrite` again"
        )
    if meta["frame_rate_hz"] != FRAME_RATE_HZ:
        raise PreparedMatchError(f"{folder}: {meta['frame_rate_hz']} Hz, expected {FRAME_RATE_HZ}")

    return meta


def read_match(folder: Path) -> Match:
    """Load a prepared match. Its arrays are read-only, like a freshly loaded match's."""

    folder = Path(folder)
    meta = _read_meta(folder)
    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, np.ndarray] = {}
    with np.load(folder / TRACKING_FILE, allow_pickle=False) as arrays:
        for period in meta["periods"]:
            tracking[period] = TrackingSequence(*(arrays[f"p{period}_{name}"] for name in _ARRAYS))
            frames[period] = arrays[f"p{period}_frames"]

    events = tuple(_event_from_json(event) for event in meta["events"])
    return freeze(Match(meta["match_id"], tracking, frames, events))


def list_prepared(corpus_dir: Path, datasets: Sequence[str] | None = None) -> list[PreparedMatch]:
    """Every finished prepared match, by dataset then match ID.

    ``datasets`` limits the list to those datasets; the default is every dataset present.
    """

    root = Path(corpus_dir)
    if not root.is_dir():
        return []

    present = sorted(folder.name for folder in root.iterdir() if folder.is_dir())
    if datasets is not None:
        present = [dataset for dataset in present if dataset in datasets]

    return [
        PreparedMatch(dataset, folder.name, folder)
        for dataset in present
        for folder in sorted((root / dataset).iterdir())
        if (folder / MATCH_FILE).is_file()
    ]


@dataclass(frozen=True)
class PreparedCorpus(MatchStore):
    """The prepared matches in one folder."""

    folder: Path

    def __str__(self) -> str:
        return str(self.folder)

    def matches(self, datasets: Sequence[str] | None = None) -> list[PreparedMatch]:
        return list_prepared(self.folder, datasets)

    def has(self, dataset: str, match_id: str) -> bool:
        return is_prepared(self.folder, dataset, match_id)

    def save(self, match: Match, dataset: str) -> None:
        write_match(match, dataset, self.folder)
