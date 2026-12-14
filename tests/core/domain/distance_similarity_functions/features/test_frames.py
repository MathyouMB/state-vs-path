import numpy as np

from distance_similarity_functions.features import (
    DEFENSIVE_PRESSURE,
    OFFENSIVE_SUPPORT,
    Frames,
    backward_velocity,
    feature_columns,
    group_features,
)
from soccer_situation_domain import TrackingSequence


def test_backward_velocity_uses_timestamps() -> None:
    positions = np.array([[0.0], [1.0], [3.0], [6.0]])
    times = np.array([0.0, 0.5, 1.0, 2.0])

    velocity = backward_velocity(positions, times, lag=2)

    np.testing.assert_allclose(velocity, [[3.0], [5.0 / 1.5]])


def scene(ball: tuple[float, float], frames: int = 8) -> Frames:
    home = np.array([[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]])
    away = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]])
    tracking = TrackingSequence(
        timestamps=np.arange(frames) * 0.04,
        ball=np.tile(ball, (frames, 1)),
        home_players=np.repeat(home[None].astype(float), frames, axis=0),
        away_players=np.repeat(away[None].astype(float), frames, axis=0),
    )
    return Frames(tracking, "Home")


def test_the_carrier_is_the_attacker_nearest_the_ball_within_reach() -> None:
    frames = scene(ball=(10.0, 0.0))

    carrier = frames.carrier

    np.testing.assert_array_equal(carrier, np.full(8, 1))


def test_teammate_distances_leave_out_the_carrier_and_are_nearest_first() -> None:
    frames = scene(ball=(10.0, 0.0))

    distances = frames.teammate_distances

    assert distances.shape == (8, 6)
    np.testing.assert_allclose(distances[0, :3], [3.0, 4.0, 5.0])


def test_without_a_carrier_the_carrier_features_are_undefined() -> None:
    frames = scene(ball=(30.0, 30.0))

    values = feature_columns(frames, group_features([DEFENSIVE_PRESSURE, OFFENSIVE_SUPPORT]))

    assert frames.teammate_distances.shape == (0, 6)
    assert np.isnan(values).all()
