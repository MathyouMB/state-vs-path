from collections.abc import Callable

import numpy as np
import pytest

from evaluation import (
    ALL_SELECTED,
    NO_QUALIFYING_GAIN,
    BootstrapInterval,
    Candidate,
    ConfigScores,
    TargetScores,
    forward_selection,
)
from evaluation.feature_selection import qualifies, ranked
from situation_corpus import TARGET_NAMES

MATCHES = 12
PER_MATCH = 20
BASE = 0.5


def fake_evaluator(
    effects: dict[str, float], noise: float = 0.0
) -> tuple[Callable[[tuple[str, ...]], ConfigScores], list[tuple[str, ...]]]:
    """Scores whose Brier falls by each selected group's effect, on every situation alike
    (plus a fixed per-situation noise), and the compositions it was asked for."""

    rng = np.random.default_rng(0)
    jitter = rng.normal(scale=noise, size=MATCHES * PER_MATCH)
    keys = tuple((f"m{index // PER_MATCH}", str(index)) for index in range(MATCHES * PER_MATCH))
    asked: list[tuple[str, ...]] = []

    def evaluate(groups: tuple[str, ...]) -> ConfigScores:
        asked.append(groups)
        brier = 0.45 - sum(effects.get(group, 0.0) for group in groups) + jitter
        base = np.full(len(keys), BASE)
        target_scores = TargetScores(keys, brier, brier, base, base)
        return ConfigScores(dict.fromkeys(TARGET_NAMES, target_scores))

    return evaluate, asked


def test_selection_adds_groups_in_order_of_their_gain_and_stops() -> None:
    evaluate, _ = fake_evaluator({"space_control": 0.02, "team_motion": 0.01, "byline": 0.0001})

    history = forward_selection(
        "history_state",
        ["ball_position", "byline", "team_motion", "space_control", "player_speed"],
        evaluate,
        n_resamples=200,
    )

    assert history.selected == ("ball_position", "team_motion", "space_control")
    assert [iteration.winner.group for iteration in history.iterations] == [
        "space_control",
        "team_motion",
        "byline",
    ]
    assert [iteration.accepted for iteration in history.iterations] == [True, True, False]
    assert history.stopping_reason == NO_QUALIFYING_GAIN
    assert history.iterations[0].improvement.mean == pytest.approx(0.02 / BASE)


def test_every_remaining_group_is_a_candidate_every_iteration() -> None:
    evaluate, asked = fake_evaluator({"byline": 0.02, "team_motion": 0.01})

    history = forward_selection(
        "trajectory",
        ["ball_position", "byline", "team_motion", "space_control"],
        evaluate,
        n_resamples=100,
    )

    assert [len(iteration.candidates) for iteration in history.iterations] == [3, 2, 1]
    assert asked[0] == ("ball_position",)
    assert set(asked[1:4]) == {
        ("ball_position", "byline"),
        ("ball_position", "team_motion"),
        ("ball_position", "space_control"),
    }


def test_selection_stops_when_every_group_is_selected() -> None:
    evaluate, _ = fake_evaluator({"byline": 0.02, "team_motion": 0.01})

    history = forward_selection(
        "current_state", ["ball_position", "byline", "team_motion"], evaluate, n_resamples=100
    )

    assert history.selected == ("ball_position", "byline", "team_motion")
    assert history.stopping_reason == ALL_SELECTED


def test_a_tie_goes_to_the_group_whose_name_sorts_first() -> None:
    candidates = [
        Candidate("team_motion", (), 0.2),
        Candidate("byline", (), 0.2),
        Candidate("x", (), 0.1),
    ]

    order = ranked(candidates)

    assert [candidate.group for candidate in order] == ["byline", "team_motion", "x"]


def test_a_gain_qualifies_only_above_the_threshold_with_an_interval_above_zero() -> None:
    assert qualifies(BootstrapInterval(0.002, 0.0005, 0.004, 100))
    assert not qualifies(BootstrapInterval(0.0009, 0.0005, 0.002, 100))
    assert not qualifies(BootstrapInterval(0.002, -0.0001, 0.004, 100))


def test_a_noisy_gain_is_not_selected() -> None:
    evaluate, _ = fake_evaluator({"byline": 0.002}, noise=0.0)
    noisy, _ = fake_evaluator({}, noise=0.3)

    def evaluate_noisily(groups: tuple[str, ...]) -> ConfigScores:
        return noisy(groups) if "byline" in groups else evaluate(groups)

    history = forward_selection(
        "trajectory", ["ball_position", "byline"], evaluate_noisily, n_resamples=300
    )

    assert history.selected == ("ball_position",)
    assert not history.iterations[0].accepted


def test_selection_is_deterministic() -> None:
    effects = {"byline": 0.02, "team_motion": 0.02, "space_control": 0.005}

    first = forward_selection("trajectory", [*effects, "ball_position"], fake_evaluator(effects)[0])
    second = forward_selection(
        "trajectory", [*effects, "ball_position"], fake_evaluator(effects)[0]
    )

    assert first == second
    assert first.iterations[0].winner.group == "byline"
