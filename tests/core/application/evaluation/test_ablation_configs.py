import pytest

from distance_similarity_functions import FEATURE_GROUPS, spec_from_mapping
from evaluation import (
    BALL_ONLY,
    TEMPORAL_CONFIGURATIONS,
    ablation_config,
    benchmark_entries,
    category_trials,
    group_trials,
    reference_configs,
    unique_configs,
)

CURRENT = TEMPORAL_CONFIGURATIONS["current_state"]
HISTORY = TEMPORAL_CONFIGURATIONS["history_state"]
TRAJECTORY = TEMPORAL_CONFIGURATIONS["trajectory"]


def test_a_config_is_a_standard_weighted_rms_spec() -> None:
    config = ablation_config(["team_extent", "ball_position"], TRAJECTORY)

    mapping = config.mapping()
    spec = config.spec()

    assert config.groups == ("ball_position", "team_extent")
    assert mapping["frame_cost"] == "weighted_rms"
    assert mapping["time"] == {"kind": "dtw", "band_frames": 10, "last_frames": None}
    assert {group["weight"] for group in mapping["groups"]} == {1.0}
    assert spec == spec_from_mapping(mapping)
    assert dict(zip(spec.feature_names, spec.feature_scales, strict=True)) == {
        feature.name: feature.scale
        for group in ("ball_position", "team_extent")
        for feature in FEATURE_GROUPS[group].features
    }


def test_the_carrier_status_is_compared_as_the_flag() -> None:
    spec = ablation_config(["ball_position", "carrier_status"], HISTORY).spec()

    assert spec.flag is not None
    assert spec.flag.weight == 1.0
    assert [weighted.group.name for weighted in spec.groups] == ["ball_position"]


def test_the_carrier_flag_alone_is_no_distance() -> None:
    config = ablation_config(["carrier_status"], CURRENT)

    with pytest.raises(ValueError, match="at least one feature group"):
        config.spec()


def test_current_and_history_share_a_last_frame_config() -> None:
    current = ablation_config(["ball_position", "team_motion"], CURRENT)
    history = ablation_config(["team_motion", "ball_position"], HISTORY)
    trajectory = ablation_config(["ball_position", "team_motion"], TRAJECTORY)

    assert current == history
    assert current.key == history.key
    assert current.key != trajectory.key
    assert current.key.startswith("last_frame_") and trajectory.key.startswith("trajectory_")


def test_the_current_state_refuses_a_historical_summary() -> None:
    with pytest.raises(ValueError, match="may not compare"):
        ablation_config(["ball_position", "ball_progress"], CURRENT)


def test_every_category_gets_three_trials_and_history_is_ineligible_now() -> None:
    current = category_trials(CURRENT)
    history = category_trials(HISTORY)

    ineligible = [trial for trial in current if trial.config is None]

    assert len(current) == len(history) == 24
    assert {trial.subject for trial in ineligible} == {"historical_context"}
    assert all(trial.config is not None for trial in history)


def test_ball_positioning_does_not_repeat_the_ball() -> None:
    trials = {
        trial.mode: trial
        for trial in category_trials(HISTORY)
        if trial.subject == "ball_positioning"
    }

    assert trials["standalone"].config is not None
    assert trials["standalone"].config.groups == ("ball_position", "pitch_context", "byline")
    assert trials["additive"].config == trials["standalone"].config
    assert trials["removal"].config is not None
    assert not {"ball_position", "pitch_context", "byline"} & set(trials["removal"].config.groups)


def test_every_eligible_group_gets_standalone_additive_and_removal() -> None:
    trials = group_trials(TRAJECTORY)

    by_subject = {(trial.subject, trial.mode): trial for trial in trials}
    additive = by_subject[("space_control", "additive")].config
    removal = by_subject[("space_control", "removal")].config

    assert len(trials) == 29 * 3
    assert additive is not None and additive.groups == ("ball_position", "space_control")
    assert removal is not None and len(removal.groups) == 28
    assert by_subject[("ball_position", "additive")].config == ablation_config(
        BALL_ONLY, TRAJECTORY
    )


def test_the_current_state_has_24_evaluated_groups() -> None:
    trials = group_trials(CURRENT)

    evaluated = {trial.subject for trial in trials if trial.config is not None}

    assert len(evaluated) == 24


def test_references_are_ball_multi_agent_and_full() -> None:
    references = reference_configs(CURRENT)

    assert references["ball_only"].groups == ("ball_position",)
    assert references["original_multi_agent"].groups == (
        "ball_position",
        "team_centroids",
        "team_compactness",
        "team_extent",
    )
    assert len(references["full"].groups) == 24


def test_unique_configs_keep_the_first_of_each() -> None:
    first = ablation_config(["ball_position"], CURRENT)
    second = ablation_config(["ball_position", "byline"], CURRENT)

    unique = unique_configs([first, second, ablation_config(["ball_position"], HISTORY)])

    assert unique == [first, second]


def test_the_benchmark_has_every_planned_row() -> None:
    selected = {
        "current_state": ("ball_position", "team_motion"),
        "history_state": ("ball_position", "ball_progress", "team_motion"),
        "trajectory": ("ball_position", "byline"),
    }

    entries = benchmark_entries(selected)

    by_label = {(entry.table, entry.label): entry for entry in entries}
    without_history = by_label[("C", "selected_history_state-historical")].config
    with_history = by_label[("C", "selected_current_state+historical")].config

    assert [entry.label for entry in entries if entry.table == "A"] == [
        "original_ball_only",
        "play2vec",
        "original_multi_agent",
        "full_current_state",
        "full_history_state",
        "full_trajectory",
        "selected_current_state",
        "selected_history_state",
        "selected_trajectory",
    ]
    assert len([entry for entry in entries if entry.table == "B"]) == 10
    assert without_history is not None and without_history.groups == (
        "ball_position",
        "team_motion",
    )
    assert with_history is not None and len(with_history.groups) == 7
