"""A small prepared corpus of synthetic matches, shared by the moment-of-a-match commands."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from dataset_loaders.prepared import write_match
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

POSSESSION = 220
PERIOD = 8 * POSSESSION


def team(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-30, 30, (10, 2)) + np.cumsum(
        rng.normal(0, 0.2, (PERIOD, 10, 2)), axis=0
    )
    return np.concatenate([np.tile([keeper_x, 0.0], (PERIOD, 1, 1)), outfield], axis=1)


def synthetic_match(match_id: str, seed: int) -> Match:
    """Alternating 8.8 s possessions with the ball beside one possessing player."""

    rng = np.random.default_rng(seed)
    home, away = team(rng, -50.0), team(rng, 50.0)
    ball = np.empty((PERIOD, 2))
    events = []
    for i in range(PERIOD // POSSESSION):
        side = HOME if i % 2 == 0 else AWAY
        players = home if side == HOME else away
        start = i * POSSESSION
        ball[start : start + POSSESSION] = players[start : start + POSSESSION, 1 + i % 10] + 0.5
        opening = EventType.SET_PIECE if i == 0 else EventType.RECOVERY
        events.append(MatchEvent(side, opening, 1, start, None))
        events.append(MatchEvent(side, EventType.PASS, 1, start + 60, start + 80))
        ending = [EventType.BALL_LOST, EventType.SHOT][i % 2]
        events.append(MatchEvent(side, ending, 1, start + POSSESSION - 10, start + POSSESSION - 5))
    tracking = TrackingSequence(
        np.arange(PERIOD, dtype=np.float64) * FRAME_SECONDS, ball, home, away
    )
    return Match(match_id, {1: tracking}, {1: np.arange(PERIOD, dtype=np.int64)}, tuple(events))


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("corpus")
    for i in range(3):
        write_match(synthetic_match(f"G{i}", seed=i), "metrica", path)
    return path
