import json
import mmap
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dataset_loaders.sources.soccertrack import (
    _OBJECT,
    FRAME_RATE_HZ,
    _read_ball,
    _read_roster,
    _scan_half,
    _translate,
    list_matches,
    load_match,
)
from pitch_orientation.attacking_direction import infer_attacking_directions, normalize_window
from segmentation.outcomes import label_window
from segmentation.possessions import segment_possessions
from segmentation.situations import extract_situations

ST_DIR = Path(__file__).resolve().parents[3] / "data/raw/soccertrack-v2"
MATCH = "117092"
real_data = pytest.mark.skipif(not ST_DIR.is_dir(), reason="SoccerTrack v2 raw data not downloaded")


# --- synthetic files in the real layout ---------------------------------------------------

METADATA = """<?xml version="1.0" encoding="UTF-8"?>
<root>
  <match matchId="900" matchTitle="A vs B">
    <period period="FIRST_HALF" frameStart="1.0" frameEnd="5.0" matchTimeStart="40.0" matchTimeEnd="1.0" fps="25"/>
    <period period="SECOND_HALF" frameStart="1.0" frameEnd="5.0" matchTimeStart="2700000.0" matchTimeEnd="1.0" fps="25"/>
  </match>
  <pitch width="105" height="68"/>
  <teams>
    <team id="20" name="B" nameEn="B" side="away"/>
    <team id="10" name="A" nameEn="A" side="home"/>
  </teams>
  <players>
    <player id="1" shirtNumber="1" position="GK" teamId="10"/>
    <player id="2" shirtNumber="9" position="CF" teamId="10"/>
    <player id="3" shirtNumber="1" position="GK" teamId="20"/>
  </players>
</root>
"""


def _object(frame: int, player: int, team: str, x: float, y: float) -> dict[str, Any]:
    pitch = {
        f"{axis}_bottom_{where}": value
        for where in ("left", "right", "middle")
        for axis, value in (("x", x), ("y", y))
    }
    return {
        "id": f"39010{frame:06d}{player:02d}",
        "image_id": f"39010{frame:06d}",
        "track_id": player,
        "supercategory": "object",
        "category_id": 1,
        "attributes": {"role": "player", "jersey": "7", "team": team, "player_id": player},
        "bbox_image": {"x": 1, "y": 2, "x_center": 3.0, "y_center": 4.0, "w": 5, "h": 6},
        "bbox_pitch": pitch,
        "bbox_pitch_raw": pitch,
    }


def _write_gsr(path: Path, n: int, objects: list[dict[str, Any]]) -> Path:
    document = {
        "info": {"frame_rate": 25, "seq_length": n},
        "images": [],
        "annotations": objects,
        "categories": [{"supercategory": "object", "id": 1, "name": "player"}],
    }
    path.write_text(json.dumps(document, indent=4))
    return path


def _roster(tmp_path: Path) -> Path:
    path = tmp_path / "meta.xml"
    path.write_text(METADATA)
    return path


def test_roster_sides_players_and_period_starts(tmp_path: Path) -> None:
    roster = _read_roster(_roster(tmp_path))

    assert roster.home_ids == ("1", "2") and roster.away_ids == ("3",)
    assert roster.side_of_player == {"1": "Home", "2": "Home", "3": "Away"}
    assert roster.period_start_s == {1: pytest.approx(0.04), 2: pytest.approx(2700.0)}


def test_scan_places_players_by_frame_and_slot_with_y_negated(tmp_path: Path) -> None:
    roster = _read_roster(_roster(tmp_path))
    objects = [
        _object(1, 1, "left", -45.0, 3.0),
        _object(1, 3, "right", 44.0, -2.0),
        _object(2, 2, "left", 10.0, 20.0),
    ]

    half = _scan_half(_write_gsr(tmp_path / "half.json", 3, objects), roster)

    np.testing.assert_array_equal(half.frames, [1, 2, 3])
    np.testing.assert_allclose(half.home[0, 0], [-45.0, -3.0])  # y negated
    np.testing.assert_allclose(half.home[1, 1], [10.0, -20.0])
    np.testing.assert_allclose(half.away[0, 0], [44.0, 2.0])
    assert np.isnan(half.home[2]).all()  # frame 3 has no annotations
    assert np.isnan(half.home[0, 1]).all()  # player 2 not annotated in frame 1
    assert half.side_of_label == {"left": "Home", "right": "Away"}


def test_scan_rejects_annotations_it_cannot_parse(tmp_path: Path) -> None:
    roster = _read_roster(_roster(tmp_path))
    odd = _object(1, 1, "left", 0.0, 0.0)
    odd["attributes"] = {"role": "player", "player_id": 1}  # no team or jersey
    gsr = _write_gsr(tmp_path / "half.json", 2, [_object(1, 3, "right", 1.0, 1.0), odd])

    with pytest.raises(ValueError, match="parsed 1 of 2"):
        _scan_half(gsr, roster)


def test_scan_rejects_players_missing_from_the_metadata(tmp_path: Path) -> None:
    roster = _read_roster(_roster(tmp_path))
    gsr = _write_gsr(tmp_path / "half.json", 2, [_object(1, 99, "left", 0.0, 0.0)])

    with pytest.raises(ValueError, match="99"):
        _scan_half(gsr, roster)


def test_ball_is_placed_by_frame_with_y_negated(tmp_path: Path) -> None:
    path = tmp_path / "ball.npz"
    np.savez(
        path,
        frame=np.array([1, 3], dtype=np.int32),
        x=np.array([1.5, np.nan], dtype=np.float32),
        y=np.array([2.0, 0.0], dtype=np.float32),
        status=np.array([0, -1], dtype=np.int8),
        y_flipped=np.array(False),
    )

    ball = _read_ball(path, 3)

    np.testing.assert_allclose(ball[0], [1.5, -2.0])
    assert np.isnan(ball[1]).all() and np.isnan(ball[2, 0])


# --- event translation --------------------------------------------------------------------


def _types(label: str, team: str = "Home", on_ball: str | None = "Home") -> list[tuple[str, str]]:
    return [(r.type.value, r.team) for r in _translate(label, team, on_ball)]


@pytest.mark.parametrize("label", ["PASS", "HIGH PASS", "CROSS"])
def test_passes(label: str) -> None:
    events = _types(label)

    assert events == [("PASS", "Home")]


@pytest.mark.parametrize("label", ["THROW IN", "FREE KICK"])
def test_restarts_open_with_a_set_piece(label: str) -> None:
    events = _types(label, "Away")

    assert events == [("SET PIECE", "Away"), ("PASS", "Away")]


def test_shots_and_goals_are_shots() -> None:
    shot = _types("SHOT")
    goal = _types("GOAL")

    assert shot == [("SHOT", "Home")]
    assert goal == [("SHOT", "Home")]


@pytest.mark.parametrize(
    "label", ["DRIVE", "PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK", "HEADER"]
)
def test_contests_are_recoveries_only_for_the_other_team(label: str) -> None:
    by_the_other_team = _types(label, "Away", on_ball="Home")
    by_the_same_team = _types(label, "Home", on_ball="Home")

    assert by_the_other_team == [("RECOVERY", "Away")]
    assert by_the_same_team == []  # a carry is not a pass


def test_ball_out_goes_to_the_team_last_on_the_ball() -> None:
    after_a_team_had_it = _types("OUT", "Home", on_ball="Away")
    with_no_team_on_the_ball = _types("OUT", "Home", on_ball=None)

    assert after_a_team_had_it == [("BALL OUT", "Away")]
    assert with_no_team_on_the_ball == []


# --- files --------------------------------------------------------------------------------


def test_list_matches_needs_every_file(tmp_path: Path) -> None:
    for match in ("900", "901"):
        (tmp_path / "gsr" / match).mkdir(parents=True)
        (tmp_path / "bas" / match).mkdir(parents=True)
        (tmp_path / "raw" / match).mkdir(parents=True)
        for half in ("1st", "2nd"):
            (tmp_path / "gsr" / match / f"{match}_{half}.json").touch()
        (tmp_path / "bas" / match / f"{match}_12_class_events.json").touch()
        (tmp_path / "raw" / match / f"{match}_tracker_box_metadata.xml").touch()
    (tmp_path / "ball").mkdir()
    for half in ("1st", "2nd"):
        (tmp_path / "ball" / f"900_{half}_ball.npz").touch()  # 901 has no ball files

    matches = list_matches(tmp_path)

    assert matches == ["900"]


def test_missing_files_give_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="999"):
        load_match(tmp_path, "999")


# --- real data ----------------------------------------------------------------------------


@real_data
def test_ten_matches() -> None:
    matches = list_matches(ST_DIR)

    assert len(matches) == 10


@real_data
def test_loads_real_match() -> None:
    match = load_match(ST_DIR, MATCH)
    again = load_match(ST_DIR, MATCH)

    assert again is match  # cached
    assert match.match_id == MATCH
    assert sorted(match.tracking) == [1, 2]
    for period, seq in match.tracking.items():
        frames = match.frames[period]
        assert frames[0] == 1 and np.all(np.diff(frames) == 1)
        assert np.allclose(np.diff(seq.timestamps), 1 / FRAME_RATE_HZ)
        on_pitch = (~np.isnan(seq.home_players[..., 0])).sum(1) + (
            ~np.isnan(seq.away_players[..., 0])
        ).sum(1)
        assert np.mean(on_pitch == 22) > 0.99
        assert np.mean(np.isnan(seq.ball[:, 0])) < 0.01  # interpolated everywhere (D8)
        assert np.nanmax(np.abs(seq.home_players[..., 0])) < 65
    assert match.tracking[2].timestamps[0] == pytest.approx(2700.0)  # match clock


@real_data
def test_raw_gsr_y_grows_toward_the_camera() -> None:
    """In the raw GSR, pitch y grows down the image (toward the camera)."""

    path = ST_DIR / "gsr" / MATCH / f"{MATCH}_1st.json"
    pattern = re.compile(
        rb'"y_center": ([-\d.]+),[^}]*\},\s*"bbox_pitch": \{[^}]*?'
        rb'"x_bottom_middle": ([-\d.eE]+),\s*"y_bottom_middle": ([-\d.eE]+)'
    )

    image_y, pitch_y = [], []
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for found, _ in zip(pattern.finditer(data), range(20000), strict=False):
            image_y.append(float(found.group(1)))
            pitch_y.append(float(found.group(3)))

    assert np.corrcoef(image_y, pitch_y)[0, 1] > 0.8  # raw: y grows toward the camera


@real_data
def test_y_axis_points_away_from_the_camera_after_loading() -> None:
    """The loader negates the raw GSR's y.

    The shared convention (PFF spec, Metrica docs) is x to the right of the main camera
    and y away from it, i.e. up the image.
    """

    path = ST_DIR / "gsr" / MATCH / f"{MATCH}_1st.json"
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        first = next(_OBJECT.finditer(data), None)
        assert first is not None
        frame, player, x, y = (  # read the groups while the file is still mapped
            int(first.group(1)),
            first.group(3).decode(),
            bytes(first.group(4)),
            bytes(first.group(5)),
        )

    match = load_match(ST_DIR, MATCH)
    players = np.concatenate(
        [match.tracking[1].home_players[frame - 1], match.tracking[1].away_players[frame - 1]]
    )

    assert np.isclose(players, [float(x), -float(y)]).all(axis=1).any(), player


@real_data
def test_events_use_the_metrica_vocabulary() -> None:
    match = load_match(ST_DIR, MATCH)
    counts = Counter(e.type.value for e in match.events)
    order = [(e.period, e.start_frame) for e in match.events]

    assert set(counts) <= {"SET PIECE", "PASS", "SHOT", "RECOVERY", "BALL OUT"}
    assert counts["PASS"] > 500 and counts["SHOT"] > 10
    assert all(e.team in ("Home", "Away") for e in match.events)
    assert order == sorted(order)
    for e in match.events:
        assert match.frames[e.period][0] <= e.start_frame <= match.frames[e.period][-1]


@real_data
def test_segments_orients_and_labels_like_metrica() -> None:
    match = load_match(ST_DIR, MATCH)

    windows = extract_situations(segment_possessions(match)).windows
    directions = infer_attacking_directions(match.tracking)
    labels = [label_window(normalize_window(w, directions)) for w in windows]

    assert len(windows) > 100
    assert directions[(1, "Home")] == -directions[(1, "Away")]
    assert directions[(1, "Home")] == -directions[(2, "Home")]
    assert sum(label is not None for label in labels) > 100
