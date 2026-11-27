import bz2
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dataset_loaders.pff import (
    FRAME_RATE_HZ,
    _translate,
    list_matches,
    load_match,
    resample,
)
from pitch_orientation.attacking_direction import infer_attacking_directions
from segmentation.possessions import extract_situations, segment_possessions

PFF_DIR = Path(__file__).resolve().parents[2] / "data/raw/pff-world-cup-2022"
MATCH = "10505"
real_data = pytest.mark.skipif(not PFF_DIR.is_dir(), reason="PFF raw data not downloaded")
NAN = float("nan")
SOURCE_HZ = 29.97


# --- resampling to 25 Hz ----------------------------------------------------------------


def test_resample_grid_is_25hz_on_the_same_clock() -> None:
    times = np.arange(0, 31) / SOURCE_HZ  # just over 1 s of 29.97 Hz frames
    frames, _ = resample(times, np.zeros((31, 2)), SOURCE_HZ)
    np.testing.assert_array_equal(frames, np.arange(0, 26))  # 0 .. 1.0 s at 25 Hz


def test_resample_interpolates_linearly() -> None:
    times = np.arange(0, 31) / SOURCE_HZ
    values = np.column_stack([times * 10.0, -times * 4.0])  # positions moving at constant speed
    frames, out = resample(times, values, SOURCE_HZ)
    np.testing.assert_allclose(out, np.column_stack([frames / 25 * 10.0, -frames / 25 * 4.0]))


def test_resample_keeps_extra_axes() -> None:
    times = np.arange(0, 31) / SOURCE_HZ
    players = np.repeat(np.arange(6.0).reshape(1, 3, 2), 31, axis=0)  # (T, 3 players, 2)
    _, out = resample(times, players, SOURCE_HZ)
    assert out.shape == (26, 3, 2)
    np.testing.assert_allclose(out[5], players[0])


def test_resample_propagates_missing_neighbours() -> None:
    times = np.arange(0, 31) / SOURCE_HZ
    values = np.ones((31, 2))
    values[12] = NAN  # source frame 12 is at 0.400 s, between output frames 10 and 11
    _, out = resample(times, values, SOURCE_HZ)
    missing = np.flatnonzero(np.isnan(out[:, 0]))
    assert set(missing) <= {9, 10, 11} and len(missing) >= 1
    assert not np.isnan(out[[0, 5, 20, 25]]).any()


def test_resample_marks_gaps_in_the_source_as_missing() -> None:
    times = np.concatenate([np.arange(0, 10), np.arange(20, 31)]) / SOURCE_HZ  # 10 frames lost
    frames, out = resample(times, np.ones((len(times), 2)), SOURCE_HZ)
    gap = (frames / 25 > 9 / SOURCE_HZ) & (frames / 25 < 20 / SOURCE_HZ)
    assert np.isnan(out[gap]).all()
    assert not np.isnan(out[~gap]).any()


def test_resample_needs_increasing_times() -> None:
    with pytest.raises(ValueError, match="increasing"):
        resample(np.array([0.0, 0.0, 0.1]), np.zeros((3, 2)), SOURCE_HZ)


# --- event translation ------------------------------------------------------------------


def _event(
    kind: str = "OTB",
    home: bool | None = True,
    player: int | None = 1,
    set_piece: str | None = "O",
    possession: dict[str, Any] | None = None,
    fouls: dict[str, Any] | None = None,
    out_type: str | None = None,
) -> dict[str, Any]:
    return {
        "gameEvents": {
            "gameEventType": kind,
            "homeTeam": home,
            "playerId": player,
            "setpieceType": set_piece,
            "outType": out_type,
        },
        "possessionEvents": possession,
        "fouls": fouls,
    }


SIDES = {"1": "Home", "2": "Home", "9": "Away"}


def test_set_piece_pass_becomes_set_piece_then_pass() -> None:
    event = _event(
        set_piece="T",
        possession={"possessionEventType": "PA", "passOutcomeType": "C", "receiverPlayerId": 2},
    )
    records = _translate(event, None, SIDES)
    assert [(r.type.value, r.subtype, r.team) for r in records] == [
        ("SET PIECE", "THROW IN", "Home"),
        ("PASS", "PA C", "Home"),
    ]
    assert records[1].to_player == "2"


@pytest.mark.parametrize("outcome", ["D", "B"])
def test_defended_or_blocked_pass_is_ball_lost(outcome: str) -> None:
    event = _event(possession={"possessionEventType": "PA", "passOutcomeType": outcome})
    assert [r.type.value for r in _translate(event, "Home", SIDES)] == ["BALL LOST"]


def test_cross_outcome_is_read_from_its_own_field() -> None:
    event = _event(possession={"possessionEventType": "CR", "crossOutcomeType": "D"})
    assert [r.type.value for r in _translate(event, "Home", SIDES)] == ["BALL LOST"]


def test_shot() -> None:
    event = _event(possession={"possessionEventType": "SH", "shotOutcomeType": "G"})
    assert [(r.type.value, r.subtype) for r in _translate(event, "Home", SIDES)] == [("SHOT", "G")]


def test_ball_out_goes_to_the_team_last_on_the_ball() -> None:
    out = _event(kind="OUT", home=None, player=None, set_piece=None, out_type="T")
    assert [(r.type.value, r.team) for r in _translate(out, "Away", SIDES)] == [
        ("BALL OUT", "Away")
    ]
    assert _translate(out, None, SIDES) == []


def test_touch_by_the_other_team_is_a_recovery() -> None:
    touch = _event(home=False, player=9, possession={"possessionEventType": "IT"})
    assert [(r.type.value, r.team) for r in _translate(touch, "Home", SIDES)] == [
        ("RECOVERY", "Away")
    ]
    assert _translate(touch, "Away", SIDES) == []  # same team keeps the ball


def test_foul_is_credited_to_the_fouled_players_team() -> None:
    fouled = _event(
        home=True,
        player=1,
        possession={"possessionEventType": "IT"},
        fouls={"foulType": "I", "victimPlayerId": 1, "finalCulpritPlayerId": 9},
    )
    records = _translate(fouled, "Home", SIDES)
    assert [(r.type.value, r.team, r.from_player) for r in records] == [
        ("FAULT RECEIVED", "Home", "1")
    ]


def test_substitutions_and_period_ends_are_dropped() -> None:
    assert _translate(_event(kind="SUB", set_piece=None), "Home", SIDES) == []
    assert _translate(_event(kind="END", home=None, set_piece=None), "Home", SIDES) == []


# --- files ----------------------------------------------------------------------------


def test_list_matches_needs_all_four_files(tmp_path: Path) -> None:
    for sub, suffix in (
        ("Metadata", ".json"),
        ("Rosters", ".json"),
        ("Tracking Data", ".jsonl.bz2"),
        ("Event Data", ".json"),
    ):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / f"100{suffix}").touch()
        if sub != "Event Data":
            (tmp_path / sub / f"200{suffix}").touch()  # 200 has no event file
    assert list_matches(tmp_path) == ["100"]


def test_missing_files_give_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="999"):
        load_match(tmp_path, "999")


# --- real data --------------------------------------------------------------------------


@real_data
def test_31_matches_have_tracking_and_events() -> None:
    ids = list_matches(PFF_DIR)
    assert len(ids) == 31
    assert "10503" not in ids and "10508" not in ids  # tracking but no event file


@real_data
def test_loads_real_match_at_25hz() -> None:
    match = load_match(PFF_DIR, MATCH)
    assert match.match_id == MATCH
    assert sorted(match.tracking) == [1, 2]
    for period, seq in match.tracking.items():
        frames = match.frames[period]
        assert np.all(np.diff(frames) == 1)
        np.testing.assert_array_equal(seq.timestamps, frames / FRAME_RATE_HZ)
        assert np.nanmax(np.abs(seq.home_players[..., 0])) < 60
        assert np.nanmax(np.abs(seq.home_players[..., 1])) < 40
        missing_ball = np.isnan(seq.ball[:, 0]).mean()
        assert 0.1 < missing_ball < 0.6  # the raw ball is absent in about a third of frames
    assert load_match(PFF_DIR, MATCH) is match  # cached


@real_data
def test_ball_is_the_raw_track_not_the_event_smoothed_one() -> None:
    """Rebuild the start of period 1 from the raw file, both ways, and compare."""

    match = load_match(PFF_DIR, MATCH)
    numbers, raw, smoothed = [], [], []
    seen: set[int] = set()
    with bz2.open(PFF_DIR / "Tracking Data" / f"{MATCH}.jsonl.bz2", "rt") as handle:
        for line, _ in zip(handle, range(3000), strict=False):
            frame = json.loads(line)
            if frame["frameNum"] in seen or frame["period"] != 1:
                continue
            seen.add(frame["frameNum"])
            numbers.append(frame["frameNum"])
            balls, sb = frame.get("balls") or [], frame.get("ballsSmoothed")
            raw.append((balls[0]["x"], balls[0]["y"]) if len(balls) == 1 else (NAN, NAN))
            smoothed.append((sb["x"], sb["y"]) if sb and sb.get("x") is not None else (NAN, NAN))
    times = np.array(numbers) / SOURCE_HZ
    frames, from_raw = resample(times, np.array(raw, dtype=float), SOURCE_HZ)
    _, from_smoothed = resample(times, np.array(smoothed, dtype=float), SOURCE_HZ)
    rows = frames[1:-1] - match.frames[1][0]  # skip the edges of the partial read
    loaded = match.tracking[1].ball[rows]
    np.testing.assert_allclose(loaded, from_raw[1:-1])
    both = ~np.isnan(loaded[:, 0]) & ~np.isnan(from_smoothed[1:-1, 0])
    assert both.any()
    assert not np.allclose(loaded[both], from_smoothed[1:-1][both])


@real_data
def test_event_positions_line_up_with_the_ball() -> None:
    match = load_match(PFF_DIR, MATCH)
    gaps, mirrored = [], []
    for e in match.events:
        if e.type.value in ("PASS", "SHOT") and not np.isnan(e.start_x):
            ball = match.tracking[e.period].ball[e.start_frame - match.frames[e.period][0]]
            if not np.isnan(ball[0]):
                gaps.append(np.hypot(ball[0] - e.start_x, ball[1] - e.start_y))
                mirrored.append(np.hypot(ball[0] - e.start_x, ball[1] + e.start_y))
    assert len(gaps) > 500
    assert np.median(gaps) < 6
    assert np.median(mirrored) > 20


@real_data
def test_events_use_the_metrica_vocabulary() -> None:
    match = load_match(PFF_DIR, MATCH)
    counts = Counter(e.type.value for e in match.events)
    assert set(counts) <= {
        "SET PIECE",
        "PASS",
        "BALL LOST",
        "BALL OUT",
        "SHOT",
        "RECOVERY",
        "FAULT RECEIVED",
        "CHALLENGE",
    }
    assert counts["PASS"] > 500 and counts["SHOT"] > 10 and counts["SET PIECE"] > 50
    assert all(e.team in ("Home", "Away") for e in match.events)
    order = [(e.period, e.start_frame) for e in match.events]
    assert order == sorted(order)
    for e in match.events:
        frames = match.frames[e.period]
        assert frames[0] <= e.start_frame <= frames[-1]


@real_data
def test_segments_into_situations_like_metrica() -> None:
    match = load_match(PFF_DIR, MATCH)
    segments = segment_possessions(match)
    extraction = extract_situations(segments)
    assert len(segments) > 250
    assert len(extraction.windows) > 50
    directions = infer_attacking_directions(match.tracking)
    assert directions[(1, "Home")] == -directions[(1, "Away")]
    assert directions[(1, "Home")] == -directions[(2, "Home")]
