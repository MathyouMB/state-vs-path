"""``Dtw.feature_frames``: features computed from only the last frames of each situation."""

from dataclasses import replace

import numpy as np
import pytest

from distance_similarity_functions import (
    FEATURE_GROUPS,
    DistanceSpec,
    Dtw,
    WeightedGroup,
    distance_from_spec,
    feature_table,
)
from soccer_situation_domain import FRAME_SECONDS, Situation, TrackingSequence, situation_key

FRAMES = 40
OUTFIELD = 10
KEY = ("M", "0")
TEAMS = {KEY: "Home"}
SHAPE_GROUPS = ("ball_position", "team_centroids", "team_compactness", "team_extent")


def team(rng: np.random.Generator, keeper_x: float) -> np.ndarray:
    """(FRAMES, 11, 2): a keeper on his line, then outfield players walking about."""

    start = np.column_stack([rng.uniform(-30, 30, OUTFIELD), rng.uniform(-30, 30, OUTFIELD)])
    walk = np.cumsum(rng.normal(scale=0.15, size=(FRAMES, OUTFIELD, 2)), axis=0)
    keeper = np.tile([keeper_x, 0.0], (FRAMES, 1, 1))
    return np.concatenate([keeper, start[None] + walk], axis=1)


def situation(home: np.ndarray, away: np.ndarray) -> Situation:
    times = np.arange(FRAMES) * FRAME_SECONDS
    return Situation(KEY[1], KEY[0], 1, TrackingSequence(times, home[:, 3] + 0.5, home, away))


def defender_deeper_than_his_keeper_until_the_end() -> tuple[Situation, Situation]:
    """The same final frame twice: in the second situation, a defender stands behind his own
    keeper (at x 52, the keeper at 50) in every frame before it, so that over the whole
    situation he, not the keeper, has the largest mean x."""

    rng = np.random.default_rng(0)
    home, away = team(rng, -50.0), team(rng, 50.0)
    changed = away.copy()
    changed[:-1, 1] = [52.0, 5.0]

    return situation(home, away), situation(home, changed)


def spec(feature_frames: int | None) -> DistanceSpec:
    return DistanceSpec(
        "shape",
        tuple(WeightedGroup(FEATURE_GROUPS[group]) for group in SHAPE_GROUPS),
        time=Dtw(0, 1, feature_frames),
    )


def test_features_from_the_final_frame_alone_ignore_the_frames_before_it() -> None:
    original, changed = defender_deeper_than_his_keeper_until_the_end()
    distance = distance_from_spec(spec(1), TEAMS)

    before, after = distance.raw_features(original), distance.raw_features(changed)

    assert before.shape == (1, len(spec(1).features))
    np.testing.assert_array_equal(before, after)


def test_features_from_the_whole_situation_depend_on_who_was_deepest_before() -> None:
    original, changed = defender_deeper_than_his_keeper_until_the_end()
    distance = distance_from_spec(spec(None), TEAMS)
    ball = len(FEATURE_GROUPS["ball_position"].features)

    before, after = distance.raw_features(original)[-1], distance.raw_features(changed)[-1]

    assert before[:ball].tolist() == after[:ball].tolist()
    assert not np.array_equal(before[ball:], after[ball:])


def test_the_final_frame_alone_is_the_situation_cut_to_it() -> None:
    original, _ = defender_deeper_than_his_keeper_until_the_end()
    tracking = original.tracking
    cut = replace(
        original,
        tracking=TrackingSequence(
            tracking.timestamps[-1:],
            tracking.ball[-1:],
            tracking.home_players[-1:],
            tracking.away_players[-1:],
        ),
    )

    from_final_frame = distance_from_spec(spec(1), TEAMS).raw_features(original)
    whole_of_the_cut = distance_from_spec(spec(None), TEAMS).raw_features(cut)

    np.testing.assert_array_equal(from_final_frame, whole_of_the_cut)


def test_a_feature_table_holds_the_final_frame_alone() -> None:
    original, changed = defender_deeper_than_his_keeper_until_the_end()

    table = feature_table(spec(1), [original], TEAMS)
    other = feature_table(spec(1), [changed], TEAMS)

    assert table.values[situation_key(original)].shape == (1, len(spec(1).features))
    np.testing.assert_array_equal(table.values[KEY], other.values[KEY])


def test_two_situations_compare_alike_whatever_came_before_their_final_frames() -> None:
    original, changed = defender_deeper_than_his_keeper_until_the_end()
    rng = np.random.default_rng(1)
    other = replace(situation(team(rng, -50.0), team(rng, 50.0)), id="1")
    teams = {**TEAMS, ("M", "1"): "Home"}
    distance = distance_from_spec(spec(1), teams)

    from_original, from_changed = distance(original, other), distance(changed, other)

    assert from_original == from_changed


@pytest.mark.parametrize(
    ("feature_frames", "last_frames", "message"),
    [
        (0, 1, "feature_frames must be None or >= 1"),
        (1, None, "must cover the last_frames compared"),
        (1, 5, "must cover the last_frames compared"),
    ],
)
def test_the_features_cover_at_least_the_frames_compared(
    feature_frames: int, last_frames: int | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Dtw(0, last_frames, feature_frames)
