import itertools
from pathlib import Path

import numpy as np
import pytest

from dataset_loaders.metrica import load_match
from segmentation.possessions import ball_rejection, extract_situations, segment_possessions
from soccer_situation_domain.match import EventType, Match, MatchEvent
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

NAN = float("nan")
PREFIX = 125  # 5 s at 25 Hz
REAL_GAMES = Path(__file__).resolve().parents[2] / "data/raw/metrica/data"


# --- builders ---------------------------------------------------------------------


def ev(team: str, type_: str, start: int, end: int | None = None, *, period: int = 1, subtype=None):
    return MatchEvent(
        team=team,
        type=EventType(type_),
        subtype=subtype,
        period=period,
        start_frame=start,
        start_time=start * FRAME_SECONDS,
        end_frame=end,
        end_time=end * FRAME_SECONDS if end else None,
        from_player=None,
        to_player=None,
        start_x=NAN,
        start_y=NAN,
        end_x=NAN,
        end_y=NAN,
    )


def make_match(events, period_lengths=(1000,), ball_nan_frames=()):
    """Frames are numbered continuously across periods, as in Metrica."""
    tracking, frames, first = {}, {}, 1
    for period, length in enumerate(period_lengths, start=1):
        f = np.arange(first, first + length)
        ball = np.column_stack([f.astype(float), np.zeros(length)])  # ball x == frame number
        ball[np.isin(f, list(ball_nan_frames))] = NAN
        tracking[period] = TrackingSequence(
            timestamps=f * FRAME_SECONDS,
            ball=ball,
            home_players=np.zeros((length, 2, 2)),
            away_players=np.zeros((length, 2, 2)),
        )
        frames[period] = f
        first += length
    return Match("M", ("H1", "H2"), ("A1", "A2"), tracking, frames, tuple(events))


def spans(segments):
    return [(s.possession.team_id, s.start_frame, s.end_frame, s.end_reason) for s in segments]


# --- segmentation boundaries ----------------------------------------------------------


def test_restart_passes_and_turnover() -> None:
    events = [
        ev("Home", "SET PIECE", 1, subtype="KICK OFF"),
        ev("Home", "PASS", 1, 40),
        ev("Home", "PASS", 60, 90),
        ev("Home", "BALL LOST", 120, 130),
        ev("Away", "RECOVERY", 131),
        ev("Away", "PASS", 140, 200),
        ev("Away", "SHOT", 220, 240),
    ]
    segments = segment_possessions(make_match(events))
    assert spans(segments) == [
        ("Home", 1, 130, "BALL LOST"),
        ("Away", 131, 240, "SHOT"),
    ]
    assert [s.start_reason for s in segments] == ["SET PIECE", "RECOVERY"]


def test_challenges_and_cards_do_not_change_possession() -> None:
    events = [
        ev("Home", "SET PIECE", 1),
        ev("Home", "PASS", 1, 30),
        ev("Away", "CHALLENGE", 35, subtype="TACKLE-LOST"),
        ev("Away", "CARD", 36, subtype="YELLOW"),
        ev("Home", "PASS", 40, 80),
        ev("Home", "BALL OUT", 90, 100),
    ]
    segments = segment_possessions(make_match(events))
    assert spans(segments) == [("Home", 1, 100, "BALL OUT")]
    assert all(e.type.value not in {"CHALLENGE", "CARD"} for e in segments[0].events)


def test_unmarked_team_change_splits_and_is_labelled() -> None:
    events = [
        ev("Home", "SET PIECE", 1),
        ev("Home", "PASS", 1, 50),
        ev("Away", "PASS", 70, 100),
        ev("Away", "BALL OUT", 110, 120),
    ]
    segments = segment_possessions(make_match(events))
    assert spans(segments) == [
        ("Home", 1, 50, "unmarked_turnover"),
        ("Away", 70, 120, "BALL OUT"),
    ]
    assert segments[1].start_reason == "inferred"


def test_late_ball_lost_closes_previous_possession() -> None:
    # Metrica sometimes lists the winner's RECOVERY a few frames before the loser's BALL LOST.
    events = [
        ev("Home", "SET PIECE", 1),
        ev("Home", "PASS", 1, 50),
        ev("Away", "RECOVERY", 60, subtype="THEFT"),
        ev("Home", "BALL LOST", 62, subtype="THEFT"),
        ev("Away", "PASS", 70, 150),
        ev("Away", "BALL OUT", 160, 170),
    ]
    segments = segment_possessions(make_match(events))
    assert spans(segments) == [
        ("Home", 1, 59, "BALL LOST"),
        ("Away", 60, 170, "BALL OUT"),
    ]


def test_possessions_never_overlap() -> None:
    events = [
        ev("Home", "SET PIECE", 1),
        ev("Home", "PASS", 1, 100),  # pass annotated as ending after the next restart
        ev("Away", "RECOVERY", 80),
        ev("Away", "BALL OUT", 150, 160),
    ]
    segments = segment_possessions(make_match(events))
    assert segments[0].end_frame == 79
    assert segments[1].start_frame == 80


def test_possessions_do_not_cross_period_boundary() -> None:
    events = [
        ev("Home", "SET PIECE", 900, period=1),
        ev("Home", "PASS", 900, 1200, period=1),  # end beyond period 1's last frame (1000)
        ev("Away", "SET PIECE", 1001, period=2, subtype="KICK OFF"),
        ev("Away", "BALL OUT", 1050, 1060, period=2),
    ]
    segments = segment_possessions(make_match(events, period_lengths=(1000, 1000)))
    assert spans(segments) == [
        ("Home", 900, 1000, "period_end"),
        ("Away", 1001, 1060, "BALL OUT"),
    ]
    assert [s.possession.period for s in segments] == [1, 2]


# --- tracking alignment ----------------------------------------------------------------


def test_possession_tracking_matches_its_frames() -> None:
    events = [
        ev("Away", "SET PIECE", 1050, period=2),
        ev("Away", "BALL OUT", 1100, 1150, period=2),
    ]
    match = make_match(events, period_lengths=(1000, 1000))
    (segment,) = segment_possessions(match)
    tracking = segment.possession.tracking
    assert len(tracking.timestamps) == 1150 - 1050 + 1
    np.testing.assert_array_equal(tracking.ball[:, 0], np.arange(1050, 1151))  # ball x == frame
    assert tracking.timestamps[0] == pytest.approx(1050 * FRAME_SECONDS)
    assert segment.possession.match_id == "M"
    assert segment.possession.team_id == "Away"


def test_situation_is_prefix_and_continuation_is_the_rest() -> None:
    events = [ev("Home", "SET PIECE", 101), ev("Home", "BALL OUT", 300, 400)]
    (window,) = extract_situations(segment_possessions(make_match(events))).windows
    prefix, future = window.situation.tracking, window.continuation
    assert len(prefix.timestamps) == PREFIX
    assert (window.prefix_start_frame, window.prefix_end_frame) == (101, 225)
    np.testing.assert_array_equal(prefix.ball[:, 0], np.arange(101, 226))
    np.testing.assert_array_equal(future.ball[:, 0], np.arange(226, 401))
    assert prefix.timestamps[-1] < future.timestamps[0]  # no future observations in the Situation
    assert window.situation.possession_id == window.segment.possession.id


# --- duration -------------------------------------------------------------------------


def test_too_short_possession_is_rejected() -> None:
    events = [ev("Home", "SET PIECE", 1), ev("Home", "BALL OUT", 100, PREFIX - 1)]  # 124 frames
    result = extract_situations(segment_possessions(make_match(events)))
    assert result.windows == ()
    assert result.rejections == {"too_short": 1}


def test_exactly_five_seconds_is_accepted_with_empty_continuation() -> None:
    events = [ev("Home", "SET PIECE", 1), ev("Home", "BALL OUT", 100, PREFIX)]
    (window,) = extract_situations(segment_possessions(make_match(events))).windows
    assert len(window.situation.tracking.timestamps) == PREFIX
    assert len(window.continuation.timestamps) == 0


# --- missing ball -----------------------------------------------------------------------


LENIENT = {"max_missing_ball_fraction": 0.1, "max_ball_gap_seconds": 0.4}


def test_any_missing_ball_frame_is_rejected_by_default() -> None:
    events = [ev("Home", "SET PIECE", 1), ev("Home", "BALL OUT", 200, 300)]
    result = extract_situations(segment_possessions(make_match(events, ball_nan_frames=[60])))
    assert result.windows == ()
    assert result.rejections == {"ball_missing_fraction": 1}


def test_short_ball_gaps_are_kept_as_nan_when_allowed() -> None:
    events = [ev("Home", "SET PIECE", 1), ev("Home", "BALL OUT", 200, 300)]
    match = make_match(events, ball_nan_frames=range(50, 55))  # 5 frames = 0.2 s
    (window,) = extract_situations(segment_possessions(match), **LENIENT).windows
    assert np.isnan(window.situation.tracking.ball[49:54]).all()


@pytest.mark.parametrize(
    ("nan_frames", "reason"),
    [
        (range(30, 42), "ball_gap_too_long"),  # 12 frames = 0.48 s > 0.4 s, 9.6% missing
        ([*range(10, 18), *range(30, 38)], "ball_missing_fraction"),  # 16/125 > 10%, gaps 8 frames
        ([125], "ball_missing_at_prefix_end"),  # last observed frame of the prefix
    ],
)
def test_unusable_ball_prefix_is_rejected(nan_frames, reason) -> None:
    events = [ev("Home", "SET PIECE", 1), ev("Home", "BALL OUT", 200, 300)]
    match = make_match(events, ball_nan_frames=nan_frames)
    result = extract_situations(segment_possessions(match), **LENIENT)
    assert result.windows == ()
    assert result.rejections == {reason: 1}


def test_ball_rejection_accepts_complete_track() -> None:
    assert ball_rejection(np.zeros((PREFIX, 2))) is None


# --- real data ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
@pytest.mark.parametrize("game", ["Sample_Game_1", "Sample_Game_2"])
def test_real_game_invariants(game: str) -> None:
    match = load_match(REAL_GAMES / game)
    segments = segment_possessions(match)
    result = extract_situations(segments)
    assert len(segments) > 300 and len(result.windows) > 100
    for a, b in itertools.pairwise(segments):
        if a.possession.period == b.possession.period:
            assert a.end_frame < b.start_frame
    for s in segments:
        frames = match.frames[s.possession.period]
        assert frames[0] <= s.start_frame <= s.end_frame <= frames[-1]
        assert all(e.period == s.possession.period for e in s.events)
    for w in result.windows:
        assert len(w.situation.tracking.timestamps) == PREFIX
        assert not np.isnan(w.situation.tracking.ball).any()
        assert w.situation.period == w.segment.possession.period
    assert sum(result.rejections.values()) + len(result.windows) == len(segments)
