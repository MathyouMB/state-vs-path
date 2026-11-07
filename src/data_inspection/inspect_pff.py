"""Inspect one PFF World Cup match without expanding its tracking archive."""

from __future__ import annotations

import bz2
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .inspection import InspectionResult
from .view import format_result


def _load_array(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not value or not isinstance(value[0], dict):
        raise ValueError(f"expected a non-empty JSON array of objects in {path}")
    return value


def _ids(paths: list[Path]) -> set[str]:
    return {path.stem for path in paths if path.stem.isdigit()}


def _dated_event_priority(path: Path) -> datetime:
    """Order fallback event snapshots by their human-readable directory date."""

    try:
        return datetime.strptime(path.parent.name, "%B %d, %Y")
    except ValueError:
        return datetime.min


def _event_file(event_root: Path, match_id: str) -> Path | None:
    """Prefer the canonical event export, then the newest dated snapshot."""

    canonical = event_root / f"{match_id}.json"
    if canonical.is_file():
        return canonical
    candidates = list(event_root.glob(f"*/{match_id}.json"))
    return max(candidates, key=_dated_event_priority) if candidates else None


def _roster_player(
    roster: list[dict[str, Any]], team_name: str, tracking_player: dict[str, Any]
) -> dict[str, Any] | None:
    jersey = str(tracking_player.get("jerseyNum"))
    for entry in roster:
        if (
            entry.get("team", {}).get("name") == team_name
            and str(entry.get("shirtNumber")) == jersey
        ):
            player = entry.get("player", {})
            return {
                "id": player.get("id"),
                "name": player.get("nickname"),
                "positionGroupType": entry.get("positionGroupType"),
            }
    return None


def inspect(root: Path) -> InspectionResult:
    tracking_files = sorted((root / "Tracking Data").glob("*.jsonl.bz2"))
    metadata_files = sorted((root / "Metadata").glob("*.json"))
    roster_files = sorted((root / "Rosters").glob("*.json"))
    event_files = sorted((root / "Event Data").rglob("*.json"))
    if not tracking_files:
        raise ValueError(f"no tracking archives found under {root / 'Tracking Data'}")

    metadata_ids = _ids(metadata_files)
    roster_ids = _ids(roster_files)
    event_ids = _ids(event_files)
    tracking_ids = {path.name.removesuffix(".jsonl.bz2") for path in tracking_files}
    corpus_ids = tracking_ids | metadata_ids | roster_ids | event_ids

    # Prefer a tracking match for which every companion source is available.
    complete_ids = tracking_ids & metadata_ids & roster_ids & event_ids
    match_id = sorted(complete_ids or tracking_ids, key=int)[0]
    tracking_file = root / "Tracking Data" / f"{match_id}.jsonl.bz2"
    metadata_file = root / "Metadata" / f"{match_id}.json"
    roster_file = root / "Rosters" / f"{match_id}.json"
    event_file = _event_file(root / "Event Data", match_id)

    records = []
    with bz2.open(tracking_file, "rt", encoding="utf-8") as handle:
        for _ in range(3):
            line = handle.readline()
            if not line:
                break
            records.append(json.loads(line))
    if len(records) < 2:
        raise ValueError(f"expected at least two tracking records in {tracking_file}")

    metadata = _load_array(metadata_file)[0] if metadata_file.is_file() else {}
    roster = _load_array(roster_file) if roster_file.is_file() else []
    standalone_events = _load_array(event_file) if event_file is not None else []

    first = records[0]
    delta = records[1]["periodElapsedTime"] - first["periodElapsedTime"]
    derived_rate = 1.0 / delta
    declared_rate = metadata.get("fps")
    home_name = metadata.get("homeTeam", {}).get("name", "home")
    away_name = metadata.get("awayTeam", {}).get("name", "away")
    first_home = first["homePlayers"][0] if first.get("homePlayers") else {}
    first_away = first["awayPlayers"][0] if first.get("awayPlayers") else {}
    pitch = (metadata.get("stadium", {}).get("pitches") or [{}])[0]

    example = {
        "gameRefId": first.get("gameRefId"),
        "frameNum": first["frameNum"],
        "period": first["period"],
        "periodElapsedTime": first["periodElapsedTime"],
        "home_first": first_home,
        "home_first_roster": _roster_player(roster, home_name, first_home),
        "away_first": first_away,
        "away_first_roster": _roster_player(roster, away_name, first_away),
        "ball": first["balls"][0] if first.get("balls") else None,
    }

    embedded_event = first.get("game_event") or {}
    standalone_event = standalone_events[0] if standalone_events else {}
    standalone_game_event = standalone_event.get("gameEvents") or {}
    event_delta = None
    if standalone_event.get("eventTime") is not None and first.get("videoTimeMs") is not None:
        event_delta = first["videoTimeMs"] / 1000 - standalone_event["eventTime"]
    event_source = str(event_file.relative_to(root)) if event_file is not None else "unavailable"
    event_sync = (
        f"first standalone event differs from tracking video time by {event_delta:.6f} s"
        if event_delta is not None
        else "no first-event timing comparison available"
    )

    return InspectionResult(
        dataset="PFF World Cup 2022",
        status=(
            f"loaded ({len(tracking_ids)}/{len(corpus_ids)} tracking matches; "
            f"metadata {len(metadata_ids)}, rosters {len(roster_ids)}, events {len(event_ids)})"
        ),
        match=f"{home_name} vs {away_name} ({match_id})",
        tracking_file=str(tracking_file),
        sampling_rate=(
            f"{declared_rate} Hz in match metadata; {derived_rate:.3f} Hz derived from "
            f"{delta:.6f} s frame spacing"
        ),
        frames=f"loaded frames {first['frameNum']}–{records[-1]['frameNum']}",
        match_id="metadata id, tracking gameRefId, and filename; continuation frames may set gameRefId null",
        frame_number="frameNum",
        clock="videoTimeMs, periodElapsedTime, periodGameClockTime, and period",
        player_id=(
            "tracking uses jerseyNum; join team + jerseyNum to per-match Rosters/{id}.json "
            "for player.id, then players.csv for global player details"
        ),
        team=(
            f"separate homePlayers/awayPlayers arrays; metadata identifies {home_name} as home "
            f"and {away_name} as away"
        ),
        player_position="raw and smoothed x/y coordinates; raw observations also include scalar speed",
        ball_position="balls and ballsSmoothed x/y/z arrays, each with visibility",
        velocity="scalar player speed on raw observations; no x/y velocity components",
        pitch=(
            f"center-origin metric coordinates; metadata pitch is {pitch.get('length')} x "
            f"{pitch.get('width')} m"
        ),
        attacking_direction=(
            f"metadata homeTeamStartLeft={metadata.get('homeTeamStartLeft')}; "
            f"extra-time value={metadata.get('homeTeamStartLeftExtraTime')}"
        ),
        visibility=(
            "per-object visibility (for example VISIBLE/ESTIMATED) plus player confidence; "
            "broadcast coverage can omit players"
        ),
        events=(
            f"yes; selected {event_source}. Separate events use eventTime/startTime/endTime in video "
            f"seconds ({event_sync}); tracking frames embed game_event and possession_event objects. "
            f"First event: {standalone_game_event.get('gameEventType') or embedded_event.get('game_event_type')}"
        ),
        home_players=(
            f"{len(first.get('homePlayers', []))} observations in example; "
            f"{sum(entry.get('team', {}).get('name') == home_name for entry in roster)} roster entries"
        ),
        away_players=(
            f"{len(first.get('awayPlayers', []))} observations in example; "
            f"{sum(entry.get('team', {}).get('name') == away_name for entry in roster)} roster entries"
        ),
        example_frame=example,
        notes=[
            "Raw and smoothed positions coexist and differ materially; later normalization must choose and document one.",
            (
                f"The local corpus has {len(corpus_ids)} match IDs but only {len(tracking_ids)} tracking archives; "
                "metadata, rosters, or events alone do not make a match usable for tracking retrieval."
            ),
            (
                f"Event Data contains {len(event_files)} JSON files for {len(event_ids)} matches across canonical "
                "and dated snapshots; these are versioned duplicates, not additional matches."
            ),
        ],
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/pff-world-cup-2022"))))


if __name__ == "__main__":
    main()
