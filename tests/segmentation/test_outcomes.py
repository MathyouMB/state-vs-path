from pathlib import Path

import numpy as np
import pytest

from dataset_loaders.sources.metrica import load_match
from pitch_orientation.attacking_direction import infer_attacking_directions, normalize_window
from segmentation.outcomes import (
    ended_inside_window,
    label_window,
    next_action,
    possession_end,
    reaches_final_third,
)
from segmentation.possessions import PossessionSegment, segment_possessions
from segmentation.situations import SituationWindow, extract_situations
from soccer_situation_domain.events import NextAction, PossessionEnd
from soccer_situation_domain.match import EventType, MatchEvent
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

NAN = float("nan")
PREFIX_END = 125  # the window covers frames 1..125
REAL_GAMES = Path(__file__).resolve().parents[2] / "data/raw/metrica/data"


def ev(type_: str, start: int, team: str = "Home") -> MatchEvent:
    return MatchEvent(
        team=team,
        type=EventType(type_),
        period=1,
        start_frame=start,
        end_frame=start + 1,
    )


def tracking(ball_x: list[float]) -> TrackingSequence:
    n = len(ball_x)
    ball = np.column_stack([ball_x, np.zeros(n)])
    return TrackingSequence(
        timestamps=np.asarray(np.arange(n) * FRAME_SECONDS, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )


def window(
    events: list[MatchEvent], end_reason: str, continuation_ball_x: list[float] | None = None
) -> SituationWindow:
    seq = tracking([0.0] * PREFIX_END)
    possession = Possession(id="P", match_id="M", period=1, team_id="Home", tracking=seq)
    segment = PossessionSegment(
        possession=possession,
        start_frame=1,
        end_frame=PREFIX_END + len(continuation_ball_x or []),
        events=tuple(events),
        start_reason="RECOVERY",
        end_reason=end_reason,
    )
    situation = Situation(id="S", match_id="M", period=1, tracking=seq)
    return SituationWindow(
        situation=situation,
        continuation=tracking(continuation_ball_x if continuation_ball_x is not None else [0.0]),
        segment=segment,
        prefix_start_frame=1,
        prefix_end_frame=PREFIX_END,
    )


# --- ended inside the window ----------------------------------------------------------


@pytest.mark.parametrize("closing", ["BALL LOST", "BALL OUT", "SHOT", "FAULT RECEIVED"])
def test_closing_event_inside_window_means_no_labels(closing: str) -> None:
    w = window([ev("RECOVERY", 1), ev("PASS", 40), ev(closing, PREFIX_END)], closing)

    ended = ended_inside_window(w)
    labels = label_window(w)

    assert ended
    assert labels is None


def test_closing_event_after_window_is_labelled() -> None:
    w = window([ev("RECOVERY", 1), ev("SHOT", PREFIX_END + 1)], "SHOT")

    ended = ended_inside_window(w)
    labels = label_window(w)

    assert not ended
    assert labels is not None


@pytest.mark.parametrize("reason", ["unmarked_turnover", "next_restart", "period_end"])
def test_possessions_without_closing_event_never_count_as_ended(reason: str) -> None:
    w = window([ev("PASS", 10)], reason)

    ended = ended_inside_window(w)

    assert not ended


# --- next action --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("type_", "expected"),
    [
        ("PASS", NextAction.PASS),
        ("SHOT", NextAction.SHOT),
        ("BALL LOST", NextAction.LOSS),
        ("BALL OUT", NextAction.LOSS),
        ("FAULT RECEIVED", NextAction.STOPPAGE),
    ],
)
def test_next_action_is_first_event_after_window(type_: str, expected: NextAction) -> None:
    w = window([ev("PASS", 50), ev(type_, PREFIX_END + 10), ev("SHOT", PREFIX_END + 90)], "SHOT")

    action = next_action(w)

    assert action is expected


def test_events_inside_window_are_not_the_next_action() -> None:
    w = window([ev("SHOT", PREFIX_END), ev("PASS", PREFIX_END + 1)], "BALL LOST")

    action = next_action(w)

    assert action is NextAction.PASS


def test_unknown_event_types_are_skipped() -> None:
    w = window([ev("CHALLENGE", PREFIX_END + 1), ev("PASS", PREFIX_END + 5)], "BALL LOST")

    action = next_action(w)

    assert action is NextAction.PASS


def test_no_later_event_and_unmarked_turnover_is_a_loss() -> None:
    w = window([ev("PASS", 60)], "unmarked_turnover")

    action = next_action(w)

    assert action is NextAction.LOSS


@pytest.mark.parametrize("reason", ["next_restart", "period_end"])
def test_no_later_event_otherwise_is_undefined(reason: str) -> None:
    w = window([ev("PASS", 60)], reason)

    action = next_action(w)

    assert action is None


# --- possession end ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("SHOT", PossessionEnd.SHOT),
        ("BALL LOST", PossessionEnd.TURNOVER),
        ("unmarked_turnover", PossessionEnd.TURNOVER),
        ("BALL OUT", PossessionEnd.OUT_OF_PLAY),
        ("FAULT RECEIVED", PossessionEnd.FOUL_WON),
        ("next_restart", None),
        ("period_end", None),
    ],
)
def test_possession_end_maps_end_reason(reason: str, expected: PossessionEnd | None) -> None:
    w = window([ev("PASS", PREFIX_END + 1)], reason)

    end = possession_end(w)

    assert end is expected


# --- final third ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ball_x", "expected"),
    [
        ([0.0, 10.0, 17.5], False),  # the boundary itself is not in the final third
        ([0.0, 17.6, 0.0], True),  # touching it once is enough
        ([-30.0, -20.0], False),  # own third
        ([NAN, 20.0], True),  # missing frames are ignored
        ([NAN, NAN], None),  # nothing observed
        ([], None),  # no continuation
    ],
)
def test_reaches_final_third(ball_x: list[float], expected: bool | None) -> None:
    w = window([ev("PASS", PREFIX_END + 1)], "BALL LOST", continuation_ball_x=ball_x)

    reached = reaches_final_third(w)

    assert reached is expected


def test_window_itself_does_not_count_for_final_third() -> None:
    w = window([ev("PASS", PREFIX_END + 1)], "BALL LOST", continuation_ball_x=[0.0])
    w.situation.tracking.ball[:, 0] = 40.0  # deep in the final third, but inside the window

    reached = reaches_final_third(w)

    assert reached is False


# --- real data ------------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_real_labels_cover_every_situation_that_did_not_end_inside_its_window() -> None:
    match = load_match(REAL_GAMES / "Sample_Game_1")
    directions = infer_attacking_directions(match.tracking)
    windows = [
        normalize_window(w, directions)
        for w in extract_situations(segment_possessions(match)).windows
    ]

    labels = [label_window(w) for w in windows]
    kept = [lab for lab in labels if lab is not None]

    assert 0 < len(kept) < len(windows)
    assert all(lab.next_action is not None for lab in kept)
    assert all(lab.possession_end is not None for lab in kept)
    assert {lab.next_action for lab in kept} >= {NextAction.PASS, NextAction.LOSS}
    assert any(lab.reaches_final_third for lab in kept)
    assert not all(lab.reaches_final_third for lab in kept)
