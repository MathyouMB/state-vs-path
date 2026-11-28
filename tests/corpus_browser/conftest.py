"""Shared fixtures for the corpus browser tests."""

import numpy as np
import pytest

from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")


@pytest.fixture
def sample_match() -> Match:
    """Period 1: 10 frames numbered from 101, 2 home and 3 away slots, one untracked ball."""

    n = 10
    ball = np.stack([np.arange(n, dtype=np.float64), np.zeros(n)], axis=1)
    ball[4] = NAN
    home = np.full((n, 2, 2), 1.0)
    home[:, 1] = NAN  # a substitute who never plays
    away = np.full((n, 3, 2), -1.0)
    seq = TrackingSequence(400 + 0.04 * np.arange(n), ball, home, away)
    return Match(
        match_id="M1",
        tracking={1: seq},
        frames={1: np.arange(101, 101 + n, dtype=np.int64)},
        events=(
            MatchEvent(HOME, EventType.SET_PIECE, 1, 101, None),
            MatchEvent(HOME, EventType.PASS, 1, 102, 104),
            MatchEvent(HOME, EventType.BALL_LOST, 1, 105, None),
            MatchEvent(AWAY, EventType.RECOVERY, 1, 106, None),
            MatchEvent(AWAY, EventType.SHOT, 1, 108, 109),
        ),
    )
