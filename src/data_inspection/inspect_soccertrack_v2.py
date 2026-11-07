"""Inspect bounded pitch-space samples from the SoccerTrack-v2 release."""

from __future__ import annotations

import ast
import csv
import json
import mmap
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .inspection import InspectionResult
from .view import format_result


def _value_start(data: mmap.mmap, key: str) -> int:
    marker = json.dumps(key).encode()
    position = data.find(marker)
    if position < 0:
        raise ValueError(f"could not find {key!r} in memory-mapped JSON")
    position = data.find(b":", position + len(marker)) + 1
    while data[position] in b" \t\r\n":
        position += 1
    return position


def _decode_at(data: mmap.mmap, position: int) -> tuple[Any, int]:
    """Decode one JSON value without loading the multi-gigabyte document."""

    decoder = json.JSONDecoder()
    window = 64 * 1024
    while True:
        end = min(len(data), position + window)
        text = data[position:end].decode("utf-8")
        try:
            value, consumed = decoder.raw_decode(text)
            return value, position + len(text[:consumed].encode("utf-8"))
        except json.JSONDecodeError:
            if end == len(data) or window >= 16 * 1024 * 1024:
                raise
            window *= 2


def _top_level_value(path: Path, key: str) -> Any:
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        value, _ = _decode_at(data, _value_start(data, key))
        return value


def _array_items(path: Path, key: str) -> Iterator[dict[str, Any]]:
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        position = _value_start(data, key)
        if data[position] != ord("["):
            raise ValueError(f"{key!r} is not an array in {path}")
        position += 1
        while True:
            while data[position] in b" \t\r\n,":
                position += 1
            if data[position] == ord("]"):
                return
            value, position = _decode_at(data, position)
            if isinstance(value, dict):
                yield value


def _frame_number(image_id: str | int) -> int:
    """Extract the shipped one-based six-digit frame suffix."""

    return int(str(image_id)[-6:])


def _sample_gsr(path: Path, frame_limit: int = 3) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = _top_level_value(path, "info")
    frames: dict[int, list[dict[str, Any]]] = {}
    for annotation in _array_items(path, "annotations"):
        if annotation.get("supercategory") != "object":
            continue
        frame = _frame_number(annotation["image_id"])
        if frame not in frames and len(frames) == frame_limit:
            break
        frames.setdefault(frame, []).append(annotation)
    return info, [{"frame": frame, "objects": objects} for frame, objects in sorted(frames.items())]


def _read_npy_member(archive: zipfile.ZipFile, name: str) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """Read the primitive arrays used by the small ball NPZ without NumPy."""

    with archive.open(name) as handle:
        if handle.read(6) != b"\x93NUMPY":
            raise ValueError(f"invalid NPY member {name}")
        major, _minor = struct.unpack("BB", handle.read(2))
        length_format = "<H" if major == 1 else "<I"
        header_length = struct.unpack(length_format, handle.read(struct.calcsize(length_format)))[0]
        header = ast.literal_eval(handle.read(header_length).decode("latin1").strip())
        payload = handle.read()

    scalar_format = {
        "|b1": "?",
        "|i1": "b",
        "<i4": "i",
        "<f4": "f",
    }.get(header["descr"])
    if scalar_format is None:
        raise ValueError(f"unsupported NPY dtype {header['descr']} in {name}")
    scalar_size = struct.calcsize(scalar_format)
    values = struct.unpack(f"<{len(payload) // scalar_size}{scalar_format}", payload)
    return header, values


def _ball_sample(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        arrays = {
            name: _read_npy_member(archive, f"{name}.npy")[1]
            for name in ("frame", "x", "y", "status")
        }
        y_flipped = _read_npy_member(archive, "y_flipped.npy")[1][0]
    missing = sum(x != x or y != y for x, y in zip(arrays["x"], arrays["y"], strict=True))
    return {
        "rows": len(arrays["frame"]),
        "first": {
            "frame": arrays["frame"][0],
            "x": arrays["x"][0],
            "y": arrays["y"][0],
            "status": arrays["status"][0],
        },
        "second": {
            "frame": arrays["frame"][1],
            "x": arrays["x"][1],
            "y": arrays["y"][1],
            "status": arrays["status"][1],
        },
        "missing_xy": missing,
        "status_counts": dict(sorted(Counter(arrays["status"]).items())),
        "y_flipped": y_flipped,
    }


def _raw_metadata(path: Path) -> dict[str, Any]:
    tree = ET.parse(path)
    root = tree.getroot()
    match = root.find("match")
    pitch = root.find("pitch")
    teams = root.findall("./teams/team")
    players = root.findall("./players/player")
    if match is None or pitch is None:
        raise ValueError(f"missing match or pitch metadata in {path}")
    return {
        "match": dict(match.attrib),
        "periods": [dict(period.attrib) for period in match.findall("period")],
        "pitch": dict(pitch.attrib),
        "teams": [dict(team.attrib) for team in teams],
        "players": {player.attrib["id"]: dict(player.attrib) for player in players},
    }


def _summarize_frame(frame: dict[str, Any], players: dict[str, dict[str, str]]) -> dict[str, Any]:
    objects = frame["objects"]
    side_counts = Counter(obj.get("attributes", {}).get("team") for obj in objects)
    roles = Counter(obj.get("attributes", {}).get("role") for obj in objects)
    example = objects[0]
    attributes = example.get("attributes", {})
    pitch = example.get("bbox_pitch", {})
    provider_player = players.get(str(attributes.get("player_id")), {})
    return {
        "frame": frame["frame"],
        "object_count": len(objects),
        "team_side_counts": dict(side_counts),
        "role_counts": dict(roles),
        "first_object": {
            "track_id": example.get("track_id"),
            "player_id": attributes.get("player_id"),
            "jersey": attributes.get("jersey"),
            "role": attributes.get("role"),
            "team_side": attributes.get("team"),
            "provider_team_id": provider_player.get("teamId"),
            "x": pitch.get("x_bottom_middle"),
            "y": pitch.get("y_bottom_middle"),
        },
    }


def _team_mapping(
    frames: list[dict[str, Any]], players: dict[str, dict[str, str]]
) -> dict[str, list[str]]:
    mapping: dict[str, set[tuple[str | None, str | None]]] = {}
    for frame in frames:
        for obj in frame["objects"]:
            attributes = obj.get("attributes", {})
            player = players.get(str(attributes.get("player_id")), {})
            side = attributes.get("team")
            if side and player:
                mapping.setdefault(side, set()).add(
                    (player.get("teamId"), player.get("teamNameEn"))
                )
    return {
        side: sorted(f"{team_id} ({name})" for team_id, name in teams)
        for side, teams in mapping.items()
    }


def inspect(root: Path) -> InspectionResult:
    match_dirs = sorted(path for path in (root / "gsr").iterdir() if path.is_dir())
    if not match_dirs:
        raise ValueError(f"no GSR matches found under {root / 'gsr'}")
    match_id = match_dirs[0].name
    half_files = sorted(match_dirs[0].glob("*.json"))
    first_half = next(path for path in half_files if "_1st" in path.name)
    second_half = next(path for path in half_files if "_2nd" in path.name)
    ball_file = root / "ball" / f"{match_id}_1st_ball.npz"
    bas_file = root / "bas" / match_id / f"{match_id}_12_class_events.json"
    raw_dir = root / "raw" / match_id
    raw_metadata_file = raw_dir / f"{match_id}_tracker_box_metadata.xml"
    mot_file = root / "mot" / f"{match_id}.txt"

    info, sampled_frames = _sample_gsr(first_half)
    _second_info, second_half_frames = _sample_gsr(second_half, frame_limit=1)
    ball = _ball_sample(ball_file)
    metadata = _raw_metadata(raw_metadata_file)
    with bas_file.open(encoding="utf-8") as handle:
        bas = json.load(handle)
    actions = bas.get("actions", [])
    first_action = actions[0] if actions else {}
    with mot_file.open(encoding="utf-8") as handle:
        mot_row = next(csv.reader(handle))

    fps = float(info["frame_rate"])
    example = _summarize_frame(sampled_frames[0], metadata["players"])
    ball_frame = ball["second"] if ball["first"]["x"] != ball["first"]["x"] else ball["first"]
    example["time_from_half_start_s"] = (example["frame"] - 1) / fps
    example["ball_example"] = ball_frame

    first_half_teams = _team_mapping(sampled_frames, metadata["players"])
    second_half_teams = _team_mapping(second_half_frames, metadata["players"])

    source_periods = [period for period in metadata["periods"] if period.get("frameStart") != "nan"]
    pitch = metadata["pitch"]
    first_event_frame = first_action.get("frame")
    first_event_position = first_action.get("position")
    event_alignment = "unknown"
    if first_event_frame is not None and first_event_position is not None:
        expected_frame = round(int(first_event_position) * fps / 1000) + 1
        event_alignment = (
            f"event frame {first_event_frame}; time-derived one-based frame {expected_frame}"
        )

    return InspectionResult(
        dataset="SoccerTrack-v2",
        status=(
            f"loaded pitch-space sample; {len(match_dirs)} matches, "
            f"{sum(len(list(path.glob('*.json'))) for path in match_dirs)} GSR half files"
        ),
        match=f"{metadata['match'].get('matchTitle')} ({match_id})",
        tracking_file=str(first_half),
        sampling_rate=f"{fps:g} Hz (GSR info.frame_rate and raw period metadata)",
        frames=(
            f"sampled object annotations for frames {sampled_frames[0]['frame']}–{sampled_frames[-1]['frame']}; "
            f"first-half sequence declares {info.get('seq_length')} frames"
        ),
        match_id=(
            f"provider match ID {match_id} in paths/BAS/raw metadata; GSR info also has internal "
            f"game_id={info.get('game_id')} and sequence id={info.get('id')}"
        ),
        frame_number=(
            "one-based frame suffix in GSR image_id/file_name; ball frame is the same one-based index; "
            "BAS carries the aligned frame explicitly"
        ),
        clock=(
            "no per-frame timestamp field in GSR; derive seconds from (frame-1)/25 within each half. "
            "BAS position is milliseconds from the first frame of its half and gameTime carries half + clock"
        ),
        player_id=(
            "attributes.player_id is the persistent provider identity; track_id is half-local; jersey and role "
            "are also present. Raw metadata maps player_id to provider teamId"
        ),
        team=(
            f"GSR/BAS use per-half left/right sides; first-half mapping: {first_half_teams}; "
            f"second-half mapping: {second_half_teams}. Raw metadata supplies stable home/away team IDs"
        ),
        player_position=(
            "bbox_pitch.x_bottom_middle/y_bottom_middle in metres; bbox_pitch_raw is also present. "
            "bbox_image is pixel-space and is not the P4-a representation"
        ),
        ball_position=(
            f"auxiliary NPZ has one x/y row per GSR frame ({ball['rows']} first-half rows), status codes, "
            f"and y_flipped={ball['y_flipped']}"
        ),
        velocity="not provided for GSR players or auxiliary ball track",
        pitch=(
            f"{pitch.get('width')} x {pitch.get('height')} m, centre origin; x follows pitch length and "
            "y follows pitch width in the fixed main-camera orientation"
        ),
        attacking_direction=(
            "left/right team-side labels are fixed within each half; the sampled provider teams swap labels at "
            "half-time. There is no explicit attack-vector field, so resolve stable team identity through raw "
            "metadata before any attack-direction normalization"
        ),
        visibility=(
            "GSR object rows have no per-player visibility/confidence flag; an absent object row is missing. "
            "Image records carry labeling flags. Ball NaN x/y marks missing "
            f"({ball['missing_xy']} sampled-half rows); "
            f"ball status counts are {ball['status_counts']} but the integer meanings are not documented locally"
        ),
        events=(
            f"BAS provides {len(actions)} events for both halves with class, team side, player_id, position-ms, "
            f"and aligned frame ({event_alignment}); first event is {first_action.get('label')}. "
            "Release v1.2 aligns GSR, BAS, and ball by half-local frame"
        ),
        home_players="provider roster available in raw metadata; GSR uses side labels rather than home/away",
        away_players="provider roster available in raw metadata; GSR uses side labels rather than home/away",
        example_frame=example,
        notes=[
            (
                "Use GSR object annotations plus the auxiliary ball NPZ as the primary P4-a state source: "
                "they are full-match, pitch-space, frame-aligned, and identity-bearing."
            ),
            (
                "The shipped GSR schema is a SoccerNet-COCO object, not the flat-record schema described in "
                "older documentation; this inspector memory-maps and samples it instead of json.load-ing "
                "multi-gigabyte files."
            ),
            (
                f"The release has {len(half_files)} GSR halves ({first_half.name}, {second_half.name}); raw "
                f"provider metadata lists {len(source_periods)} source periods, including an unreleased extra period."
            ),
            (
                f"Raw/calibration contains {len(list(raw_dir.iterdir()))} provenance files used to construct/project "
                "GSR; retain for audit, not retrieval input."
            ),
            (
                f"MOT is a separate four-minute image-space benchmark; first row frame/id/bbox={mot_row[:6]}. "
                "It has no ball and is not the full-match pitch-space corpus."
            ),
            (
                "The auxiliary ball track is reconstructed from event anchors with linear interpolation, not "
                "independently observed every frame; preserve that provenance in the canonical design."
            ),
        ],
    )


def main() -> None:
    print(format_result(inspect(Path("data/raw/soccertrack-v2"))))


if __name__ == "__main__":
    main()
