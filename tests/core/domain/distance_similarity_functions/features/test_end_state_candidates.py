import numpy as np
import pytest

import distance_similarity_functions.features as features
from distance_similarity_functions.end_state import END_STATE_GROUPS, REJECTED_FEATURES
from distance_similarity_functions.features import (
    BALL_MOTION_OVER_1S,
    BALL_PEAK_SPEED,
    BALL_PROGRESS,
    BALL_START,
    CARRIER_MOTION,
    NEAREST_DEFENDERS,
    OFFSIDE_LINE,
    ONE_SECOND_FRAMES,
    PASSING_LANES,
    SPACE_CONTROL,
    Feature,
    FeatureGroup,
    Frames,
    feature_columns,
    group_features,
)
from soccer_situation_domain import PITCH_LENGTH_M, TrackingSequence

FRAME_SECONDS = 0.04
# Home (in possession, attacking +x): keeper, the player on the ball at (10, 0), a teammate
# straight ahead at (20, 0), one wide at (10, 15), and four far back.
HOME = np.array(
    [[-50, 0], [10.5, 0], [20, 0], [10, 15], [-20, 20], [-20, -20], [-30, 0]], dtype=float
)
# Away: keeper, a defender on the line to the teammate ahead, the rest away from the ball.
AWAY = np.array([[52, 0], [15, 0.5], [40, 25], [40, -25], [-5, 30], [-5, -30], [45, 0]], float)


def frames_of(
    home: np.ndarray = HOME, away: np.ndarray = AWAY, ball: np.ndarray | None = None, n: int = 8
) -> Frames:
    def moving(players: np.ndarray) -> np.ndarray:
        return players if players.ndim == 3 else np.repeat(players[None], n, axis=0)

    ball_track = np.tile([10.0, 0.0], (n, 1)) if ball is None else ball
    tracking = TrackingSequence(
        np.arange(len(ball_track)) * FRAME_SECONDS, ball_track, moving(home), moving(away)
    )
    return Frames(tracking, "Home")


def values(group: FeatureGroup, name: str, frames: Frames) -> np.ndarray:
    (feature,) = group.named(name)
    return feature.values(frames)


def test_every_rejected_feature_is_a_feature_end_state_does_not_use() -> None:
    used = {feature.name for feature in group_features(END_STATE_GROUPS)}
    rejected = {feature.name for row in REJECTED_FEATURES.values() for feature in row}

    candidate_groups = [
        group
        for group in vars(features).values()
        if isinstance(group, FeatureGroup) and group not in END_STATE_GROUPS
    ]
    assert not rejected & used
    assert rejected == {feature.name for feature in group_features(candidate_groups)}


def test_every_row_of_the_development_log_has_features() -> None:
    rows = REJECTED_FEATURES

    assert len(rows) == 18
    assert all(row and all(isinstance(f, Feature) for f in row) for row in rows.values())


def test_a_defender_on_the_line_closes_that_passing_lane() -> None:
    frames = frames_of()

    lanes = feature_columns(frames, PASSING_LANES.features)[0]

    # Open: the wide teammate and the four far back (the defender at (15, 0.5) blocks the
    # teammate ahead; the player on the ball is the passer). Forward: none. Under 25 m: the
    # wide teammate.
    np.testing.assert_array_equal(lanes, [5.0, 0.0, 1.0])


def test_moving_the_defender_off_the_line_opens_the_forward_lane() -> None:
    away = AWAY.copy()
    away[1] = [15, 5]

    lanes = feature_columns(frames_of(away=away), PASSING_LANES.features)[0]

    np.testing.assert_array_equal(lanes, [6.0, 1.0, 2.0])


def test_teams_mirrored_across_halfway_control_half_the_pitch_less_the_tied_cells() -> None:
    attackers = np.array([[x, y] for x in (5.0, 20.0, 35.0) for y in (-20.0, 0.0, 20.0)][:7])
    defenders = attackers * [-1.0, 1.0]

    share = values(SPACE_CONTROL, "attacking_control_pitch", frames_of(attackers, defenders))

    # Cells centred on halfway are as near both teams and go to the defenders.
    np.testing.assert_allclose(share, round(PITCH_LENGTH_M / 2) / PITCH_LENGTH_M)


def test_attackers_control_the_box_when_only_they_are_near_it() -> None:
    attackers = HOME.copy()
    attackers[2:4] = [[45, -5], [45, 5]]

    share = values(SPACE_CONTROL, "attacking_control_box", frames_of(home=attackers))

    assert (share > 0.5).all()


def test_the_offside_line_is_the_second_last_defender_keeper_included() -> None:
    line = OFFSIDE_LINE.features[0].values(frames_of())

    np.testing.assert_array_equal(line, np.full(8, 45.0))


def test_the_next_nearest_defenders_are_sorted_by_distance_to_the_ball() -> None:
    distances = feature_columns(frames_of(), NEAREST_DEFENDERS.features)[0]

    second, third = np.sort(np.linalg.norm(AWAY - [10, 0], axis=1))[1:3]
    np.testing.assert_allclose(distances[:2], [second, third])


def test_start_and_progress_read_the_first_frame() -> None:
    n = 10
    ball = np.column_stack([np.linspace(0, 9, n), np.linspace(5, -4, n)])
    frames = frames_of(ball=ball, n=n)

    start_x = values(BALL_START, "start_ball_x", frames)
    progress = feature_columns(frames, BALL_PROGRESS.features)

    np.testing.assert_array_equal(start_x, np.zeros(n))
    np.testing.assert_allclose(progress[-1], [9.0, -9.0, 9.0])


def test_the_furthest_x_never_falls_back() -> None:
    ball = np.column_stack([[0, 5, 3, 8, 1, 1], np.zeros(6)]).astype(float)

    furthest = values(BALL_PROGRESS, "ball_furthest_x", frames_of(ball=ball, n=6))

    np.testing.assert_array_equal(furthest, [0, 5, 5, 8, 8, 8])


def test_the_peak_speed_over_one_second_forgets_older_frames() -> None:
    n = 2 * ONE_SECOND_FRAMES + 10
    step = np.where(np.arange(n) < 15, 0.8, 0.04)  # 20 m/s for 15 frames, then 1 m/s
    ball = np.column_stack([np.cumsum(step), np.zeros(n)])
    frames = frames_of(ball=ball, n=n)

    last_second = values(BALL_PEAK_SPEED, "ball_peak_speed_1s", frames)
    so_far = values(BALL_PEAK_SPEED, "ball_peak_speed_so_far", frames)

    assert last_second[-1] == pytest.approx(1.0)
    assert so_far[-1] == pytest.approx(20.0)


def test_velocity_over_one_second_is_undefined_in_the_first_second() -> None:
    n = ONE_SECOND_FRAMES + 5
    ball = np.column_stack([np.arange(n) * 0.2, np.zeros(n)])  # 5 m/s along x

    velocity = values(BALL_MOTION_OVER_1S, "ball_velocity_1s_x", frames_of(ball=ball, n=n))

    assert np.isnan(velocity[:ONE_SECOND_FRAMES]).all()
    np.testing.assert_allclose(velocity[ONE_SECOND_FRAMES:], 5.0)


def test_the_carriers_velocity_is_the_nearest_attackers() -> None:
    n = 12
    home = np.repeat(HOME[None], n, axis=0)
    home[:, 1, 1] = np.arange(n) * 0.12  # 3 m/s along y
    ball = home[:, 1] - [0.5, 0.0]

    velocity = feature_columns(frames_of(home=home, ball=ball, n=n), CARRIER_MOTION.features)

    np.testing.assert_allclose(velocity[-1], [0.0, 3.0, 3.0])
