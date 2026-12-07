"""``last_frames``: the DTW distances on only the end of each situation."""

from collections.abc import Callable

import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

FRAMES = 30
LAST = 8
PLAYERS = 8
TEAMS = {("M", str(i)): "Home" for i in range(6)}

type DTWDistance = BallDTWDistance | MultiAgentDistance | InteractionAwareDistance
type Build = Callable[[int | None], DTWDistance]

each_distance = pytest.mark.parametrize(
    "build",
    [
        lambda last: BallDTWDistance(last_frames=last),
        lambda last: MultiAgentDistance(TEAMS, last_frames=last),
        lambda last: InteractionAwareDistance(TEAMS, last_frames=last),
    ],
    ids=["ball", "multi_agent", "interaction"],
)


def situation(i: int) -> Situation:
    """Players who drift, with the ball near one of the team in possession."""

    rng = np.random.default_rng(i)
    start = rng.uniform(-30, 30, (2, 1, PLAYERS, 2))
    home, away = start + np.cumsum(rng.normal(0, 0.2, (2, FRAMES, PLAYERS, 2)), axis=1)
    times = np.arange(FRAMES) * FRAME_SECONDS
    return Situation(str(i), "M", 1, TrackingSequence(times, home[:, 1] + 0.5, home, away))


@each_distance
def test_the_features_are_the_whole_situations_last_rows(build: Build) -> None:
    whole = build(None).frame_features(situation(0))

    last = build(LAST).frame_features(situation(0))

    np.testing.assert_array_equal(last, whole[-LAST:])


@each_distance
def test_every_frame_is_the_default(build: Build) -> None:
    query, candidate = situation(0), situation(1)

    every_frame = build(FRAMES)(query, candidate)

    assert every_frame == build(None)(query, candidate)


@each_distance
def test_batched_distances_and_bounds_use_the_same_frames(build: Build) -> None:
    query, *candidates = [situation(i) for i in range(6)]
    distance = build(LAST)

    batched = distance.distances_to(query, candidates)
    bounds = distance.lower_bounds_to(query, candidates)

    one_by_one = [distance(query, candidate) for candidate in candidates]
    np.testing.assert_allclose(batched, one_by_one, rtol=1e-12)
    assert (bounds <= batched + 1e-12).all()
    assert not np.allclose(batched, build(None).distances_to(query, candidates))


@each_distance
def test_more_frames_than_the_situation_has_are_rejected(build: Build) -> None:
    with pytest.raises(ValueError, match=f"at least {FRAMES + 1} frames"):
        build(FRAMES + 1)(situation(0), situation(1))


@each_distance
def test_no_frames_are_rejected(build: Build) -> None:
    with pytest.raises(ValueError, match="last_frames must be"):
        build(0)
