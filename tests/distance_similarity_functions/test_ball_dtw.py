from itertools import pairwise

import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import (
    BallDTWDistance,
    MissingBallObservationError,
    check_window,
    dtw_distance,
)
from distance_similarity_functions.base import DistanceFunction
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

N = 125  # 5 s at 25 Hz


def situation(ball: np.ndarray, sid: str = "s") -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.arange(n) * 0.04,
        ball=ball,
        home_players=np.zeros((n, 11, 2)),
        away_players=np.zeros((n, 11, 2)),
    )
    return Situation(id=sid, match_id="m", period=1, tracking=tracking)


def straight_run(n: int = N, speed: float = 0.4) -> np.ndarray:
    """Ball moving along +x at `speed` metres per frame (10 m/s at 25 Hz)."""
    return np.column_stack([np.arange(n) * speed, np.zeros(n)])


def lockstep(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b, axis=1).mean())


# --- identical / shifted ---------------------------------------------------------------


def test_identical_trajectories_have_zero_distance() -> None:
    ball = straight_run()

    distance = BallDTWDistance()(situation(ball), situation(ball.copy()))

    assert distance == 0.0


def test_stationary_ball_shifted_by_d_metres_scores_d() -> None:
    a = np.tile([10.0, 5.0], (N, 1))
    b = a + np.array([3.0, 4.0])  # 5 m away

    distance = dtw_distance(a, b)

    assert distance == pytest.approx(5.0)


def test_spatially_shifted_trajectory_scores_positive_and_grows_with_shift() -> None:
    a = straight_run()

    near = dtw_distance(a, a + np.array([0.0, 2.0]))
    far = dtw_distance(a, a + np.array([0.0, 8.0]))

    assert near == pytest.approx(2.0)  # perpendicular shift: no alignment can do better
    assert far == pytest.approx(8.0)
    assert 0 < near < far


# --- symmetry ------------------------------------------------------------------------------


def test_distance_is_symmetric() -> None:
    rng = np.random.default_rng(0)
    a = np.cumsum(rng.normal(size=(N, 2)), axis=0)
    b = np.cumsum(rng.normal(size=(N, 2)), axis=0)
    metric = BallDTWDistance(window=10)

    forward = metric(situation(a), situation(b))
    backward = metric(situation(b), situation(a))

    assert forward == pytest.approx(backward)


# --- temporal distortion -----------------------------------------------------------------


def test_delay_within_window_costs_less_than_lockstep() -> None:
    a = straight_run()
    delay = 5
    b = np.vstack([np.repeat(a[:1], delay, axis=0), a[:-delay]])  # same path, 0.2 s late

    distance = dtw_distance(a, b, window=10)

    assert distance < 0.5 * lockstep(a, b)


def test_local_speed_change_is_absorbed_by_warping() -> None:
    # Same path, but b dwells at the start and catches up later (all within the band).
    t = np.linspace(0, 1, N)
    warped_t = t**1.15
    a = np.column_stack([t * 50, np.sin(t * 3) * 10])
    b = np.column_stack([warped_t * 50, np.sin(warped_t * 3) * 10])

    distance = dtw_distance(a, b, window=10)

    assert distance < 0.5 * lockstep(a, b)


def test_window_zero_is_lockstep_and_wider_window_never_costs_more() -> None:
    rng = np.random.default_rng(1)
    a = np.cumsum(rng.normal(size=(N, 2)), axis=0)
    b = np.cumsum(rng.normal(size=(N, 2)), axis=0)

    costs = [dtw_distance(a, b, window=w) for w in (0, 2, 5, 10, 25, N)]

    assert costs[0] == pytest.approx(lockstep(a, b))
    assert all(later <= earlier + 1e-12 for earlier, later in pairwise(costs))


def test_result_is_finite_and_non_negative() -> None:
    rng = np.random.default_rng(2)

    for _ in range(5):
        a, b = rng.uniform(-50, 50, size=(2, N, 2))

        value = dtw_distance(a, b)

        assert np.isfinite(value) and value >= 0


# --- missing observations ----------------------------------------------------------------


@pytest.mark.parametrize("frame", [0, 60, N - 1])
def test_missing_ball_observation_is_rejected(frame: int) -> None:
    a = straight_run()
    b = straight_run()
    b[frame] = np.nan

    with pytest.raises(MissingBallObservationError, match="1 frame"):
        BallDTWDistance()(situation(a), situation(b))


def test_missing_error_is_a_value_error() -> None:
    assert issubclass(MissingBallObservationError, ValueError)


# --- invalid inputs ----------------------------------------------------------------------


def test_unequal_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        dtw_distance(straight_run(N), straight_run(N - 1))


@pytest.mark.parametrize(
    "bad",
    [np.zeros(N), np.zeros((N, 1)), np.zeros((0, 2)), np.zeros((N, 2, 2))],
    ids=["1d", "one-column", "empty", "3d"],
)
def test_malformed_trajectory_is_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        dtw_distance(bad, bad)


def test_infinite_values_are_rejected() -> None:
    a = straight_run()
    a[3, 0] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        dtw_distance(a, straight_run())


@pytest.mark.parametrize("window", [-1, 2.5, True])
def test_invalid_window_is_rejected(window) -> None:
    with pytest.raises(ValueError, match="window"):
        BallDTWDistance(window=window)

    with pytest.raises(ValueError, match="window"):
        dtw_distance(straight_run(), straight_run(), window=window)


@pytest.mark.parametrize("window", [0, 10])
def test_check_window_accepts_a_non_negative_int(window: int) -> None:
    check_window(window)


@pytest.mark.parametrize("window", [-1, 2.5, True, np.int64(3)])
def test_check_window_rejects_anything_else(window) -> None:
    with pytest.raises(ValueError, match="window must be a non-negative integer"):
        check_window(window)


def test_extra_columns_such_as_height_are_ignored() -> None:
    a = straight_run()
    with_z = np.column_stack([a, np.full(N, 9.0)])

    distance = dtw_distance(a, with_z)

    assert distance == 0.0


# --- protocol ------------------------------------------------------------------------------


def test_satisfies_distance_function_protocol() -> None:
    metric: DistanceFunction = BallDTWDistance()

    distance = metric(situation(straight_run()), situation(straight_run()))

    assert distance == 0.0
