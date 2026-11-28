"""Inspect IDSSE/Sportec metadata and a bounded tracking sample when available."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from .inspection import InspectionResult, is_lfs_pointer, lfs_object_size
from .view import format_result


def _local_name(tag: str) -> str:
    """An XML tag without its ``{namespace}`` prefix."""

    return tag.rsplit("}", 1)[-1]


def _first_event(path: Path) -> dict[str, str]:
    for _, element in ET.iterparse(path, events=("end",)):
        if _local_name(element.tag) == "Event":
            child_type = _local_name(element[0].tag) if len(element) else "unknown"
            result = dict(element.attrib)
            result["type"] = child_type
            if len(element):
                result.update({f"event_{key}": value for key, value in element[0].attrib.items()})
            return result
    return {}


def _bounded_tracking_sample(path: Path, limit: int = 3) -> list[dict]:
    """Read a few observations from the first object-centric FrameSet."""

    observations: list[dict] = []
    frame_set: dict[str, str] | None = None
    for event, element in ET.iterparse(path, events=("start", "end")):
        local_name = _local_name(element.tag)
        if event == "start" and local_name == "FrameSet":
            frame_set = dict(element.attrib)
        elif event == "end" and local_name == "Frame" and frame_set is not None:
            observations.append({"object": frame_set, "observation": dict(element.attrib)})
            element.clear()
            if len(observations) >= limit:
                break
    return observations


def inspect(root: Path) -> InspectionResult:
    metadata_file = sorted(root.glob("DFL_02_01_matchinformation_*.xml"))[0]
    event_file = sorted(root.glob("DFL_03_02_events_raw_*.xml"))[0]
    tracking_file = sorted(root.glob("DFL_04_03_positions_raw_observed_*.xml"))[0]

    metadata_root = ET.parse(metadata_file).getroot()
    general = metadata_root.find(".//General")
    environment = metadata_root.find(".//Environment")
    teams = metadata_root.findall(".//Teams/Team")
    event = _first_event(event_file)
    assert general is not None and environment is not None

    pointer = is_lfs_pointer(tracking_file)
    frames = [] if pointer else _bounded_tracking_sample(tracking_file)
    left = event.get("event_TeamLeft", "not exposed by first event")
    right = event.get("event_TeamRight", "not exposed by first event")
    notes = [
        "Sportec stores one object trajectory per FrameSet rather than one complete multi-agent record per XML element.",
        "Sportec event and tracking feeds use different native origins/y-axis conventions; Kloppy handles this distinction.",
        "Events and tracking both carry absolute timestamps; later synchronization should preserve provider timing rather than rely on row order.",
    ]
    if pointer:
        notes.insert(
            0,
            f"The 134-byte file points to a {lfs_object_size(tracking_file)}-byte LFS object that is not materialized locally.",
        )

    return InspectionResult(
        dataset="IDSSE (Sportec)",
        status="blocked: tracking payload is a Git LFS pointer" if pointer else "loaded",
        match=f"{general.get('MatchTitle')} ({general.get('MatchId')})",
        tracking_file=str(tracking_file),
        sampling_rate="25 Hz (dataset documentation)",
        frames="0 tracking frames loaded (pointer detected)"
        if pointer
        else f"loaded {len(frames)} frame elements",
        match_id="General.MatchId in metadata; also encoded in all filenames/feeds",
        frame_number="Frame.N (example starts at 10000)",
        clock="absolute Frame.T timestamp; period from FrameSet.GameSection",
        player_id="FrameSet.PersonId, joined to metadata PersonId",
        team="FrameSet.TeamId, joined to metadata TeamId; special referee/BALL FrameSets also occur",
        player_position="Frame X/Y in metres",
        ball_position="BALL FrameSet X/Y/Z in metres",
        velocity="scalar Frame.S provided for players and ball; raw D/A channels are also present",
        pitch=(
            f"{environment.get('PitchX')} x {environment.get('PitchY')} m; native tracking is center-origin, y upward; "
            "native event coordinates use a different origin/y convention"
        ),
        attacking_direction=f"first-half kickoff event declares TeamLeft={left}, TeamRight={right}",
        visibility="no explicit player visibility flag; absent object/frame means missing data; ball has BallStatus",
        events=(
            "yes; synchronized Sportec XML feed with EventTime and match/player/team IDs "
            f"(first event: {event.get('type')} at {event.get('EventTime')})"
        ),
        home_players=f"{sum(team.get('Role') == 'home' for team in teams)} home team in metadata",
        away_players=f"{sum(team.get('Role') == 'guest' for team in teams)} guest team in metadata",
        example_frame=frames[0] if frames else None,
        notes=notes,
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/idsse"))))


if __name__ == "__main__":
    main()
