import numpy as np
import pytest

import distance_similarity_functions.features as features
from distance_similarity_functions.end_state import END_STATE_GROUPS
from distance_similarity_functions.features import (
    BALL_MOTION,
    BALL_POSITION,
    Feature,
    FeatureGroup,
    Frames,
    feature_columns,
    group_features,
)
from soccer_situation_domain import TrackingSequence

GROUPS = [value for value in vars(features).values() if isinstance(value, FeatureGroup)]


def still_scene(frames: int = 8) -> Frames:
    home = np.array([[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]])
    away = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]])
    tracking = TrackingSequence(
        timestamps=np.arange(frames) * 0.04,
        ball=np.tile([10.0, 3.0], (frames, 1)),
        home_players=np.repeat(home[None].astype(float), frames, axis=0),
        away_players=np.repeat(away[None].astype(float), frames, axis=0),
    )
    return Frames(tracking, "Home")


def test_each_feature_is_one_file_in_its_groups_folder() -> None:
    modules = {
        type(feature).__module__: (group.name, feature.name)
        for group in GROUPS
        for feature in group.features
    }

    assert modules == {
        f"distance_similarity_functions.features.{group}.{name}": (group, name)
        for group, name in modules.values()
    }


def test_every_feature_has_a_distinct_name() -> None:
    names = [feature.name for feature in group_features(GROUPS)]

    assert len(names) == len(set(names))


def test_end_state_compares_fourteen_groups_of_thirty_seven_features() -> None:
    features = group_features(END_STATE_GROUPS)

    assert (len(END_STATE_GROUPS), len(features)) == (14, 37)


def test_named_picks_a_groups_features_in_the_order_asked() -> None:
    picked = BALL_POSITION.named("ball_y", "ball_x")

    assert [feature.name for feature in picked] == ["ball_y", "ball_x"]


def test_named_rejects_a_feature_the_group_does_not_have() -> None:
    with pytest.raises(KeyError, match="ball_position has no features"):
        BALL_POSITION.named("ball_z")


def test_a_reflection_negates_exactly_the_y_features() -> None:
    mirrored = {feature.name for feature in group_features(GROUPS) if feature.mirrored}

    assert mirrored == {
        feature.name for feature in group_features(GROUPS) if feature.name.endswith("_y")
    }


def test_every_feature_has_a_positive_scale() -> None:
    scales = [feature.scale for feature in group_features(GROUPS)]

    assert all(scale > 0 for scale in scales)


def test_a_group_is_always_defined_only_if_each_of_its_features_is() -> None:
    position, motion = BALL_POSITION.always_defined, BALL_MOTION.always_defined

    assert position and not motion


def test_group_features_lists_the_groups_features_in_order() -> None:
    names = [feature.name for feature in group_features([BALL_MOTION, BALL_POSITION])]

    assert names == ["ball_velocity_x", "ball_velocity_y", "ball_speed", "ball_x", "ball_y"]


def test_feature_columns_stacks_each_features_values() -> None:
    frames = still_scene()

    columns = feature_columns(frames, BALL_POSITION.features)

    np.testing.assert_array_equal(columns, np.tile([10.0, 3.0], (8, 1)))


def test_a_feature_is_defined_by_its_values() -> None:
    class Doubled(Feature):
        name = "doubled_ball_x"
        scale = 1.0

        def values(self, frames: Frames) -> np.ndarray:
            return 2 * frames.ball[:, 0]

    values = Doubled().values(still_scene())

    np.testing.assert_array_equal(values, np.full(8, 20.0))
