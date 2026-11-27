import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dataset_loaders.idsse import (
    FRAME_RATE_HZ,
    _period_starts,
    _PeriodClock,
    list_matches,
    load_match,
)
from pitch_orientation.attacking_direction import infer_attacking_directions
from segmentation.possessions import extract_situations, segment_possessions

IDSSE_DIR = Path(__file__).resolve().parents[2] / "data/raw/idsse"
MATCH = "DFL-MAT-J03WMX"
real_data = pytest.mark.skipif(not IDSSE_DIR.is_dir(), reason="IDSSE raw data not downloaded")


# --- period clock: event time -> tracking frame ---------------------------------------------

T0 = datetime(2023, 5, 27, 13, 30, 12, 600000, tzinfo=UTC)


def test_frame_at_counts_25_frames_per_second_from_the_first_frame() -> None:
    clock = _PeriodClock(first_frame=10000, last_frame=80000, start=T0)
    assert clock.frame_at(T0) == 10000
    assert clock.frame_at(T0 + timedelta(seconds=2)) == 10050
    assert clock.frame_at(T0 + timedelta(milliseconds=39)) == 10001  # rounds to nearest


def test_frame_at_clips_to_the_period() -> None:
    clock = _PeriodClock(first_frame=10000, last_frame=10100, start=T0)
    assert clock.frame_at(T0 - timedelta(seconds=1)) == 10000  # event before tracking starts
    assert clock.frame_at(T0 + timedelta(hours=1)) == 10100


# --- raw period starts --------------------------------------------------------------------


def _frameset(section: str, person: str, first_n: int, t: str) -> str:
    return (
        f'<FrameSet GameSection="{section}" MatchId="M" TeamId="T" PersonId="{person}">\n'
        f'  <Frame N="{first_n}" T="{t}" X="1.0" Y="2.0" />\n'
        f'  <Frame N="{first_n + 1}" T="{t}" X="1.0" Y="2.0" />\n'
        "</FrameSet>\n"
    )


def test_period_starts_take_the_earliest_frame_of_each_section(tmp_path: Path) -> None:
    xml = tmp_path / "positions.xml"
    xml.write_text(
        "<PutDataRequest><Positions>\n"
        + _frameset("firstHalf", "A", 10005, "2023-05-27T13:30:12.800+00:00")
        + _frameset("firstHalf", "B", 10000, "2023-05-27T13:30:12.600+00:00")
        + _frameset("secondHalf", "A", 100000, "2023-05-27T14:35:43.360+00:00")
        + "</Positions></PutDataRequest>\n"
    )
    starts = _period_starts(xml)
    assert starts == {
        1: (10000, T0),
        2: (100000, datetime(2023, 5, 27, 14, 35, 43, 360000, tzinfo=UTC)),
    }


def test_period_starts_reject_unknown_sections(tmp_path: Path) -> None:
    xml = tmp_path / "positions.xml"
    xml.write_text(_frameset("firstHalfExtra", "A", 1, "2023-05-27T13:30:12.600+00:00"))
    with pytest.raises(ValueError, match="firstHalfExtra"):
        _period_starts(xml)


# --- files ----------------------------------------------------------------------------------


def test_list_matches_needs_all_three_files(tmp_path: Path) -> None:
    for kind in ("02_01_matchinformation", "03_02_events_raw", "04_03_positions_raw_observed"):
        (tmp_path / f"DFL_{kind}_DFL-COM-000001_DFL-MAT-AAA.xml").touch()
    (tmp_path / "DFL_04_03_positions_raw_observed_DFL-COM-000001_DFL-MAT-BBB.xml").touch()
    assert list_matches(tmp_path) == ["DFL-MAT-AAA"]


def test_missing_files_give_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="DFL-MAT-NOPE"):
        load_match(tmp_path, "DFL-MAT-NOPE")


# --- real data ------------------------------------------------------------------------------


@real_data
def test_all_seven_matches_are_listed() -> None:
    assert len(list_matches(IDSSE_DIR)) == 7


@real_data
def test_loads_real_match_with_metrica_shaped_output() -> None:
    match = load_match(IDSSE_DIR, MATCH)
    assert match.match_id == MATCH
    assert len(match.home_player_ids) == len(match.away_player_ids) == 20
    assert sorted(match.tracking) == [1, 2]
    assert (match.frames[1][0], match.frames[2][0]) == (10000, 100000)
    for period, seq in match.tracking.items():
        frames = match.frames[period]
        assert np.all(np.diff(frames) == 1)
        np.testing.assert_array_equal(seq.timestamps, frames / FRAME_RATE_HZ)
        assert seq.home_players.shape == (len(frames), 20, 2)
        on_pitch = (~np.isnan(seq.home_players[..., 0])).sum(axis=1) + (
            ~np.isnan(seq.away_players[..., 0])
        ).sum(axis=1)
        assert np.all(on_pitch == 22)
        assert not np.isnan(seq.ball).any()  # IDSSE tracks the ball in every frame
        assert np.nanmax(np.abs(seq.home_players[..., 0])) < 60
        assert np.nanmax(np.abs(seq.home_players[..., 1])) < 40
    assert load_match(IDSSE_DIR, MATCH) is match  # cached


@real_data
def test_positions_equal_the_raw_xml() -> None:
    """The first frame of every player's FrameSet, read straight from the XML."""

    match = load_match(IDSSE_DIR, MATCH)
    positions = next(IDSSE_DIR.glob(f"DFL_04_03_positions_raw_observed_*_{MATCH}.xml"))
    head = re.compile(
        rb'<FrameSet GameSection="(\w+)"[^>]*?PersonId="([^"]+)"[^>]*>\s*'
        rb'<Frame N="(\d+)"[^>]*? X="([-\d.]+)" Y="([-\d.]+)"'
    )
    slots = {pid: ("home", i) for i, pid in enumerate(match.home_player_ids)}
    slots |= {pid: ("away", i) for i, pid in enumerate(match.away_player_ids)}
    checked = 0
    for section, person, n, x, y in head.findall(positions.read_bytes()):
        pid = person.decode()
        if pid not in slots:
            continue  # referees
        period = 1 if section == b"firstHalf" else 2
        side, index = slots[pid]
        seq = match.tracking[period]
        row = int(n) - int(match.frames[period][0])
        players = seq.home_players if side == "home" else seq.away_players
        assert tuple(players[row, index]) == (float(x), float(y)), pid
        checked += 1
    assert checked >= 22


@real_data
def test_event_positions_line_up_with_the_ball() -> None:
    """Pass and shot starts sit near the tracked ball at their frame, with y the right way up.

    IDSSE's raw events are loosely annotated (a median of about 5-6 m, against 0.35 m for
    Metrica), so this checks orientation and alignment, not precision.
    """

    match = load_match(IDSSE_DIR, MATCH)
    gaps, mirrored = [], []
    for e in match.events:
        if e.type.value in ("PASS", "SHOT") and not np.isnan(e.start_x):
            seq, frames = match.tracking[e.period], match.frames[e.period]
            ball = seq.ball[e.start_frame - frames[0]]
            gaps.append(np.hypot(ball[0] - e.start_x, ball[1] - e.start_y))
            mirrored.append(np.hypot(ball[0] - e.start_x, ball[1] + e.start_y))
    assert len(gaps) > 500
    assert np.median(gaps) < 10
    assert np.median(mirrored) > 25


@real_data
def test_events_use_the_metrica_vocabulary() -> None:
    match = load_match(IDSSE_DIR, MATCH)
    events = match.events
    kickoff, first_pass = events[0], events[1]
    assert (kickoff.type.value, kickoff.subtype, kickoff.end_frame) == (
        "SET PIECE",
        "KICK OFF",
        None,
    )
    assert first_pass.type.value == "PASS" and first_pass.start_frame == kickoff.start_frame
    assert first_pass.team == kickoff.team
    counts = Counter(e.type.value for e in events)
    assert set(counts) <= {
        "SET PIECE",
        "PASS",
        "BALL LOST",
        "BALL OUT",
        "SHOT",
        "RECOVERY",
        "FAULT RECEIVED",
        "CARD",
    }
    assert counts["PASS"] > 500 and counts["SHOT"] > 10
    assert all(e.team in ("Home", "Away") for e in events)
    order = [(e.period, e.start_frame) for e in events]
    assert order == sorted(order)
    for e in events:
        frames = match.frames[e.period]
        assert frames[0] <= e.start_frame <= frames[-1]


@real_data
def test_segments_into_situations_like_metrica() -> None:
    match = load_match(IDSSE_DIR, MATCH)
    segments = segment_possessions(match)
    extraction = extract_situations(segments)
    assert len(segments) > 250
    assert len(extraction.windows) > 100
    directions = infer_attacking_directions(match.tracking)
    assert directions[(1, "Home")] == -directions[(1, "Away")]
    assert directions[(1, "Home")] == -directions[(2, "Home")]  # ends swap at half-time
