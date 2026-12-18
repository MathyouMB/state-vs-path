from dataclasses import replace

import numpy as np
import pytest

from distance_similarity_functions import FEATURE_GROUPS, feature_table
from distance_similarity_functions.features import validated_frames
from evaluation import (
    ALL_CONFIGURATIONS,
    CATEGORIES,
    FINAL_FRAME_GROUPS,
    GROUP_ORDER,
    INSTANTANEOUS_STATE,
    TEMPORAL_CLASSES,
    TEMPORAL_CONFIGURATIONS,
    category_of,
    check_taxonomy,
    ordered,
)
from soccer_situation_domain import Situation, TrackingSequence

FRAMES = 60
FRAME_SECONDS = 0.04
LAG = 5


def team(rng: np.random.Generator, keeper_x: float, frames: int) -> np.ndarray:
    """(frames, 11, 2): a keeper on his line and 10 outfield players walking about."""

    start = np.column_stack([rng.uniform(-30, 30, 10), rng.uniform(-30, 30, 10)])
    walk = np.cumsum(rng.normal(scale=0.15, size=(frames, 10, 2)), axis=0)
    keeper = np.tile([keeper_x, 0.0], (frames, 1, 1))
    return np.concatenate([keeper, start[None] + walk], axis=1)


def tracking(seed: int = 0, frames: int = FRAMES) -> TrackingSequence:
    """Home attacks +x; the ball stays at a home player's feet for the first half, then
    travels."""

    rng = np.random.default_rng(seed)
    home, away = team(rng, -50.0, frames), team(rng, 50.0, frames)
    carried = home[: frames // 2, 3] + 0.5
    travelled = carried[-1] + np.cumsum(
        rng.normal(0.4, 0.3, size=(frames - frames // 2, 2)), axis=0
    )
    ball = np.concatenate([carried, travelled])
    return TrackingSequence(np.arange(frames, dtype=np.float64) * FRAME_SECONDS, ball, home, away)


def cut(seq: TrackingSequence, start: int, stop: int) -> TrackingSequence:
    return TrackingSequence(
        seq.timestamps[start:stop],
        seq.ball[start:stop],
        seq.home_players[start:stop],
        seq.away_players[start:stop],
    )


def values(group: str, seq: TrackingSequence) -> np.ndarray:
    """(T, F): a group's features over the frames of ``seq``."""

    frames = validated_frames(seq, "Home")
    return np.column_stack([feature.values(frames) for feature in FEATURE_GROUPS[group].features])


def test_every_group_is_in_exactly_one_category() -> None:
    listed = [group for groups in CATEGORIES.values() for group in groups]

    check_taxonomy()

    assert len(CATEGORIES) == 8
    assert sorted(listed) == sorted(FEATURE_GROUPS)
    assert len(listed) == len(set(listed)) == 29
    assert set(GROUP_ORDER) == set(FEATURE_GROUPS)


def test_a_category_is_found_from_its_group() -> None:
    category = category_of("closing_speed")

    assert category == "local_interactions"


def test_the_temporal_classes_have_the_specified_sizes() -> None:
    sizes = {
        temporal_class: sum(1 for value in TEMPORAL_CLASSES.values() if value == temporal_class)
        for temporal_class in ("instantaneous", "current_motion", "historical_summary")
    }

    assert sizes == {"instantaneous": 19, "current_motion": 5, "historical_summary": 5}


def test_the_current_state_excludes_the_historical_summaries() -> None:
    current = TEMPORAL_CONFIGURATIONS["current_state"].eligible_groups
    history = TEMPORAL_CONFIGURATIONS["history_state"].eligible_groups
    trajectory = TEMPORAL_CONFIGURATIONS["trajectory"].eligible_groups

    assert (len(current), len(history), len(trajectory)) == (24, 29, 29)
    assert not [group for group in current if TEMPORAL_CLASSES[group] == "historical_summary"]
    assert set(history) == set(trajectory) == set(FEATURE_GROUPS)


def test_the_temporal_configurations_compare_as_specified() -> None:
    current, history, trajectory = (
        TEMPORAL_CONFIGURATIONS[name] for name in ("current_state", "history_state", "trajectory")
    )

    assert (current.last_frames, current.band_frames) == (1, 0)
    assert (history.last_frames, history.band_frames) == (1, 0)
    assert (trajectory.last_frames, trajectory.band_frames) == (None, 10)


def test_ordered_puts_groups_in_taxonomy_order_once() -> None:
    result = ordered(["space_control", "ball_position", "space_control"])

    assert result == ("ball_position", "space_control")
    with pytest.raises(ValueError, match="unknown"):
        ordered(["not_a_group"])


@pytest.mark.parametrize("group", sorted(FEATURE_GROUPS))
def test_every_feature_is_causal(group: str) -> None:
    """A feature at frame t is the same whether or not the frames after t exist. (The keepers
    and the observed players are chosen over the whole window; here they are unambiguous.)"""

    seq = tracking()
    full = values(group, seq)

    for frame in (LAG, FRAMES // 2, FRAMES - 1):
        truncated = values(group, cut(seq, 0, frame + 1))
        np.testing.assert_array_equal(truncated[-1], full[frame])


@pytest.mark.parametrize(
    "group", [group for group, kind in TEMPORAL_CLASSES.items() if kind == "instantaneous"]
)
def test_an_instantaneous_group_needs_only_its_frame(group: str) -> None:
    seq = tracking()
    frame = FRAMES // 3

    single = values(group, cut(seq, frame, frame + 1))
    full = values(group, seq)

    np.testing.assert_array_equal(single[0], full[frame])


@pytest.mark.parametrize(
    "group", [group for group, kind in TEMPORAL_CLASSES.items() if kind == "current_motion"]
)
def test_a_current_motion_group_needs_only_the_velocity_lag(group: str) -> None:
    seq = tracking()
    frame = FRAMES // 3

    lagged = values(group, cut(seq, frame - LAG, frame + 1))
    single = values(group, cut(seq, frame, frame + 1))
    full = values(group, seq)

    np.testing.assert_array_equal(lagged[-1], full[frame])
    assert np.isnan(single[0]).all()


@pytest.mark.parametrize(
    "group", [group for group, kind in TEMPORAL_CLASSES.items() if kind == "historical_summary"]
)
def test_a_historical_summary_needs_more_than_the_velocity_lag(group: str) -> None:
    seq = tracking()
    frame = FRAMES - 1

    lagged = values(group, cut(seq, frame - LAG, frame + 1))
    full = values(group, seq)

    assert not np.array_equal(lagged[-1], full[frame], equal_nan=True)


def test_an_unknown_group_breaks_the_taxonomy(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = {**CATEGORIES, "team_shape": ("team_centroids", "team_compactness")}
    monkeypatch.setattr("evaluation.feature_taxonomy.CATEGORIES", broken)

    with pytest.raises(ValueError, match="missing \\['team_extent'\\]"):
        check_taxonomy()


def test_a_configuration_cannot_compare_an_ineligible_group() -> None:
    current = TEMPORAL_CONFIGURATIONS["current_state"]

    kept = current.eligible(["ball_position", "ball_start"])

    assert kept == ("ball_position",)
    assert replace(current, eligible_classes=("historical_summary",)).eligible_groups == (
        "ball_start",
        "ball_progress",
        "ball_peak_speed",
        "ball_motion_over_1s",
        "team_motion_over_1s",
    )


MOTION_GROUPS = ("ball_motion", "team_motion", "player_speed", "carrier_motion", "closing_speed")
INSTANTANEOUS_GROUPS = INSTANTANEOUS_STATE.eligible_groups
# Situation metadata the features may read: the match, its period, the team in possession.
MATCH, PERIOD, POSSESSION = "M", 1, "Home"


def test_the_corrected_current_state_compares_only_instantaneous_groups() -> None:
    eligible = set(INSTANTANEOUS_GROUPS)

    assert len(eligible) == 19
    assert {TEMPORAL_CLASSES[group] for group in eligible} == {"instantaneous"}
    assert not eligible & set(MOTION_GROUPS)
    assert ALL_CONFIGURATIONS["instantaneous_state"] is INSTANTANEOUS_STATE
    assert "instantaneous_state" not in TEMPORAL_CONFIGURATIONS


def test_the_corrected_current_state_reads_the_final_frame_alone() -> None:
    configuration = INSTANTANEOUS_STATE

    timing = (configuration.last_frames, configuration.band_frames, configuration.feature_frames)

    assert configuration.comparison == "final_frame"
    assert timing == (1, 0, 1)
    assert FINAL_FRAME_GROUPS.feature_names == tuple(
        feature.name for group in INSTANTANEOUS_GROUPS for feature in FEATURE_GROUPS[group].features
    )


def with_new_past(seq: TrackingSequence, seed: int) -> TrackingSequence:
    """``seq`` with every frame before its last replaced: other players' paths, another ball,
    and in every one of those frames a defender behind his own keeper and an attacker behind
    his, so that over the whole situation they, not the keepers, are the deepest players."""

    other = tracking(seed, len(seq.timestamps))
    home, away = other.home_players.copy(), other.away_players.copy()
    home[:, 4], away[:, 4] = [-53.0, 0.0], [53.0, 0.0]

    def last_kept(new: np.ndarray, old: np.ndarray) -> np.ndarray:
        return np.concatenate([new[:-1], old[-1:]])

    return TrackingSequence(
        seq.timestamps,
        last_kept(other.ball, seq.ball),
        last_kept(home, seq.home_players),
        last_kept(away, seq.away_players),
    )


def final_frame_values(seq: TrackingSequence) -> dict[str, np.ndarray]:
    """Every instantaneous group's features at the last frame, as the corrected A computes
    them, by group."""

    situation = Situation("s", MATCH, PERIOD, seq)
    table = feature_table(FINAL_FRAME_GROUPS, [situation], {(MATCH, "s"): POSSESSION})
    return {
        group: table.raw(
            (MATCH, "s"), [feature.name for feature in FEATURE_GROUPS[group].features]
        )[-1]
        for group in INSTANTANEOUS_GROUPS
    }


# Final frames with the ball at a player's feet (so the carrier groups are defined) and
# after it has left them.
FINAL_FRAMES = (FRAMES // 3, FRAMES - 1)


@pytest.mark.parametrize("final", FINAL_FRAMES)
def test_removing_the_frames_before_the_last_changes_no_instantaneous_feature(final: int) -> None:
    seq = cut(tracking(), 0, final + 1)

    whole, alone, half = (
        final_frame_values(item)
        for item in (seq, cut(seq, final, final + 1), cut(seq, final // 2, final + 1))
    )

    for group in INSTANTANEOUS_GROUPS:
        np.testing.assert_array_equal(alone[group], whole[group], err_msg=group)
        np.testing.assert_array_equal(half[group], whole[group], err_msg=group)


@pytest.mark.parametrize("final", FINAL_FRAMES)
@pytest.mark.parametrize("seed", [1, 2])
def test_changing_the_frames_before_the_last_changes_no_instantaneous_feature(
    final: int, seed: int
) -> None:
    seq = cut(tracking(), 0, final + 1)

    original, rewritten = final_frame_values(seq), final_frame_values(with_new_past(seq, seed))

    for group in INSTANTANEOUS_GROUPS:
        np.testing.assert_array_equal(rewritten[group], original[group], err_msg=group)


def test_the_carrier_groups_are_defined_at_a_carried_final_frame() -> None:
    seq = cut(tracking(), 0, FRAMES // 3 + 1)

    values = final_frame_values(seq)

    assert values["carrier_status"].tolist() == [1.0]
    assert not np.isnan(values["defensive_pressure"]).any()


WINDOW_KEEPER_GROUPS = ("team_centroids", "team_compactness", "team_extent", "defensive_line")


@pytest.mark.parametrize("group", WINDOW_KEEPER_GROUPS)
def test_computed_over_the_whole_situation_team_shape_depends_on_earlier_frames(
    group: str,
) -> None:
    """Why E4's A was not a single-frame state: it picks each keeper as the player deepest
    on average over the whole situation, so earlier frames change the final frame's shape."""

    seq = cut(tracking(), 0, FRAMES)

    original, rewritten = values(group, seq)[-1], values(group, with_new_past(seq, 1))[-1]

    assert not np.array_equal(original, rewritten)
