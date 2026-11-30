"""Shared fixtures for the live browser tests: a small prepared corpus of synthetic matches,
and one tiny match for the playback tests."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from live_browser.live import LiveBrowser
from numpy.typing import NDArray

from dataset_loaders.prepared import write_match
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

NAN = float("nan")
POSSESSION = 220  # frames per possession
PERIOD = 10 * POSSESSION


def team(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-30, 30, (10, 2)) + np.cumsum(
        rng.normal(0, 0.2, (PERIOD, 10, 2)), axis=0
    )
    return np.concatenate([np.tile([keeper_x, 0.0], (PERIOD, 1, 1)), outfield], axis=1)


def synthetic_match(match_id: str, seed: int) -> Match:
    """One period of alternating possessions, the ball beside one possessing player."""

    rng = np.random.default_rng(seed)
    home, away = team(rng, -50.0), team(rng, 50.0)
    ball = np.empty((PERIOD, 2))
    events = []
    first = 1001
    for i in range(PERIOD // POSSESSION):
        side = HOME if i % 2 == 0 else AWAY
        players = home if side == HOME else away
        start = i * POSSESSION
        ball[start : start + POSSESSION] = players[start : start + POSSESSION, 1 + i % 10] + 0.5
        opening = EventType.SET_PIECE if i == 0 else EventType.RECOVERY
        events.append(MatchEvent(side, opening, 1, first + start, None))
        events.append(MatchEvent(side, EventType.PASS, 1, first + start + 60, first + start + 80))
        ending = [EventType.BALL_LOST, EventType.SHOT, EventType.BALL_OUT][i % 3]
        end = first + start + POSSESSION - 10
        events.append(MatchEvent(side, ending, 1, end, end + 5))
    tracking = TrackingSequence(
        timestamps=np.arange(PERIOD, dtype=np.float64) * FRAME_SECONDS,
        ball=ball,
        home_players=home,
        away_players=away,
    )
    frames = np.arange(first, first + PERIOD, dtype=np.int64)
    return Match(match_id, {1: tracking}, {1: frames}, tuple(events))


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("corpus")
    for i in range(3):
        write_match(synthetic_match(f"Sample_Game_{i + 1}", seed=i), "metrica", path)
    return path


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Prepared synthetic play: one game of the synthetic dataset ``grf``."""

    path = tmp_path_factory.mktemp("synthetic")
    write_match(synthetic_match("grf-0000", seed=9), "grf", path)
    return path


@pytest.fixture(scope="session")
def synthetic_browser(corpus_dir: Path, synthetic_dir: Path) -> Iterator[LiveBrowser]:
    """The corpus indexed, with the synthetic game to watch beside it."""

    browser = LiveBrowser(corpus_dir, threads=1, synthetic_dir=synthetic_dir)
    browser.index()
    assert browser.status()["ready"], browser.status()
    yield browser


@pytest.fixture(scope="session")
def ready_browser(corpus_dir: Path) -> Iterator[LiveBrowser]:
    browser = LiveBrowser(corpus_dir, ["metrica"], threads=1)
    browser.index()
    assert browser.status()["ready"], browser.status()
    yield browser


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
