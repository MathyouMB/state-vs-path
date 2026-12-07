import csv
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.corpus import EvaluationCorpus
from evaluation.forecasting.scoring import BootstrapInterval
from evaluation.methods import (
    ABLATIONS,
    BALL,
    END_STATE,
    INTERACTION,
    METHODS,
    Method,
)
from evaluation.report import BASE, comparisons, format_comparisons, format_table, verdict
from evaluation.run import (
    WITHOUT_SOCCERTRACK,
    EvaluationConfig,
    evaluate,
    runs_required,
    write_result,
)
from evaluation.targets import TARGET_NAMES, targets
from soccer_situation_domain.events import NextAction, PossessionEnd, SituationOutcome
from soccer_situation_domain.situation import Situation, situation_key
from soccer_situation_domain.tracking import TrackingSequence

ACTIONS, ENDS = list(NextAction), list(PossessionEnd)
DTW_DISTANCES = (BallDTWDistance, MultiAgentDistance, InteractionAwareDistance)


def situation(match: str, i: int, rng: np.random.Generator) -> Situation:
    n = 8
    ball = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    seq = TrackingSequence(
        np.arange(n, dtype=np.float64) * 0.04, ball, np.zeros((n, 1, 2)), np.zeros((n, 1, 2))
    )
    return Situation(id=f"{match}-{i}", match_id=match, period=1, tracking=seq)


def corpus(datasets: dict[str, str] | None = None, per_match: int = 8) -> EvaluationCorpus:
    """Synthetic situations with outcomes; ball-only DTW can rank them."""

    datasets = datasets or {"A": "metrica", "B": "metrica", "C": "idsse"}
    rng = np.random.default_rng(0)
    situations = tuple(situation(m, i, rng) for m in datasets for i in range(per_match))
    outcomes = {
        situation_key(s): SituationOutcome(
            next_action=ACTIONS[i % 4],
            possession_end=None if i == 3 else ENDS[(i // 2) % 4],  # one undefined label
            reaches_final_third=bool(i % 3),
        )
        for i, s in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=situations,
        outcomes=outcomes,
        teams={situation_key(s): "Home" for s in situations},
        datasets=dict(datasets),
        excluded_by_match={m: Counter({"some reason": 1}) for m in datasets},
    )


SMALL = EvaluationConfig(
    methods=(BALL,), classifiers=(), k=3, k_grid=(1, 3), max_neighbours=6, workers=1
)


def test_defaults_are_the_d6_protocol() -> None:
    config = EvaluationConfig()

    assert config.methods == tuple(METHODS)
    assert config.targets == TARGET_NAMES
    assert (config.k, config.all_k, config.max_neighbours) == (20, (5, 10, 20, 40), 60)
    assert (config.prior_strength, config.bootstrap_resamples, config.seed) == (1.0, 2000, 0)
    assert config.situation_seconds == 5.0
    assert config.last_seconds == {}


def test_primary_k_joins_the_grid() -> None:
    config = EvaluationConfig(k=15)

    assert config.all_k == (5, 10, 15, 20, 40)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: EvaluationConfig(methods=("dtw",)), "unknown methods"),
        (lambda: EvaluationConfig(targets=("goal",)), "unknown targets"),
        (lambda: EvaluationConfig(methods=()), "at least one"),
        (lambda: EvaluationConfig(situation_seconds=0.5), "situation_seconds must be"),
        (lambda: EvaluationConfig(situation_seconds=float("nan")), "situation_seconds must be"),
        (lambda: EvaluationConfig(last_seconds={"ball": 0.0}), "ball takes 0.04 to 5 "),
        (lambda: EvaluationConfig(last_seconds={"ball": float("nan")}), "ball takes 0.04 to 5 "),
        (lambda: EvaluationConfig(last_seconds={"ball": 5.1}), "ball takes 0.04 to 5 "),
        (lambda: EvaluationConfig(last_seconds={"end_state": 4.9}), "end_state takes 0.04 to 4.8"),
        (lambda: EvaluationConfig(last_seconds={"play2vec": 1.0}), "play2vec always reads"),
        (lambda: EvaluationConfig(last_seconds={"dtw": 1.0}), "not one of this run's methods"),
        (lambda: EvaluationConfig(k_grid=(0, 5)), "k must be"),
        (lambda: EvaluationConfig(max_neighbours=40), "must exceed"),
        (lambda: EvaluationConfig(workers=0), ">= 1"),
        (lambda: EvaluationConfig(retriever="kd_tree"), "unknown retriever"),
    ],
)
def test_invalid_settings_are_rejected(make: Callable[[], EvaluationConfig], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()


def test_methods_are_the_seven_distances_and_play2vec() -> None:
    names = list(METHODS)

    assert names == [
        "ball",
        "multi_agent",
        "interaction",
        "interaction_no_pressure",
        "interaction_no_support",
        "interaction_no_closing_speed",
        "end_state",
        "play2vec",
    ]
    assert [m for m, method in METHODS.items() if method.learned] == ["play2vec"]
    assert ABLATIONS == {
        "interaction_no_pressure": INTERACTION,
        "interaction_no_support": INTERACTION,
        "interaction_no_closing_speed": INTERACTION,
    }


def test_each_distance_can_compare_only_the_last_frames() -> None:
    fixed = {name: method.distance for name, method in METHODS.items() if method.distance}

    lengths = {name: build({}, 25) for name, build in fixed.items()}

    assert lengths.pop(END_STATE) == EndStateDistance({}, state_frames=25, cache=True)
    for name, distance in lengths.items():
        assert isinstance(distance, DTW_DISTANCES), name
        assert distance.last_frames == 25, name


def test_last_seconds_are_per_method() -> None:
    config = EvaluationConfig(last_seconds={"ball": 0.2, "end_state": 1.0})

    frames = {method: config.last_frames(method) for method in ("ball", "end_state", "interaction")}

    assert frames == {"ball": 5, "end_state": 25, "interaction": None}


def test_last_seconds_change_only_the_named_method() -> None:
    whole = evaluate(corpus(), SMALL)

    last = evaluate(corpus(), replace(SMALL, last_seconds={BALL: 0.08}))

    for name in TARGET_NAMES:
        before, after = whole.targets[name].by_k[3], last.targets[name].by_k[3]
        np.testing.assert_array_equal(before[BASE].brier, after[BASE].brier)
        assert not np.array_equal(before[BALL].brier, after[BALL].brier)


def test_a_learned_method_always_reads_the_whole_situation() -> None:
    with pytest.raises(ValueError, match="play2vec always reads"):
        METHODS["play2vec"].rank(corpus(), max_neighbours=6, last_frames=5)


def test_a_method_is_either_fixed_or_learned() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Method("broken")


def test_targets_can_be_chosen_and_keep_their_order() -> None:
    outcomes = corpus().outcomes

    chosen = targets(outcomes, ["final_third", "next_action"])

    assert [t.name for t in chosen] == ["next_action", "final_third"]


def test_unknown_targets_are_rejected() -> None:
    outcomes = corpus().outcomes

    with pytest.raises(ValueError, match="unknown targets"):
        targets(outcomes, ["goal"])


def test_without_dataset_drops_its_matches_everywhere() -> None:
    full = corpus({"A": "metrica", "B": "soccertrack", "C": "idsse"})

    without = full.without_dataset("soccertrack")

    assert without.matches == ["A", "C"]
    assert {m for m, _ in without.outcomes} == {m for m, _ in without.teams} == {"A", "C"}
    assert set(without.datasets) == set(without.excluded_by_match) == {"A", "C"}
    assert without.excluded == Counter({"some reason": 2})


def test_without_soccertrack_there_is_one_run() -> None:
    runs = runs_required(corpus())

    assert [label for label, _ in runs] == [""]


def test_soccertrack_means_a_second_run_without_it() -> None:
    runs = runs_required(corpus({"A": "metrica", "B": "soccertrack", "C": "idsse"}))

    assert [label for label, _ in runs] == ["", WITHOUT_SOCCERTRACK]
    assert runs[1][1].matches == ["A", "C"]


def test_evaluate_scores_every_target_k_and_method() -> None:
    seen: list[tuple[str, int, int]] = []

    result = evaluate(corpus(), SMALL, on_progress=lambda m, d, t: seen.append((m, d, t)))

    assert set(result.targets) == set(TARGET_NAMES)
    assert seen[-1] == ("ball", 24, 24)
    assert set(result.ranking_seconds) == {"ball"}
    for target_result in result.targets.values():
        assert list(target_result.by_k) == [1, 3]
        for scored in target_result.by_k.values():
            assert list(scored) == [BASE, BALL]
            assert all(0 <= s.brier.mean() <= 2 for s in scored.values())
        assert {(c.method, c.baseline) for c in target_result.comparisons} == {(BALL, BASE)}
    # possession_end skips the one situation whose label is undefined
    assert len(result.targets["possession_end"].by_k[3][BASE].brier) == 23


def test_evaluate_is_deterministic() -> None:
    a, b = evaluate(corpus(), SMALL), evaluate(corpus(), SMALL)

    for name in TARGET_NAMES:
        np.testing.assert_array_equal(
            a.targets[name].by_k[3][BALL].brier, b.targets[name].by_k[3][BALL].brier
        )
        assert a.targets[name].comparisons == b.targets[name].comparisons


def test_the_cascade_retriever_gives_identical_results() -> None:
    brute = evaluate(corpus(), SMALL)
    cascade = evaluate(corpus(), EvaluationConfig(**{**SMALL.__dict__, "retriever": "cascade"}))

    for name in TARGET_NAMES:
        np.testing.assert_array_equal(
            brute.targets[name].by_k[3][BALL].brier, cascade.targets[name].by_k[3][BALL].brier
        )
        assert brute.targets[name].comparisons == cascade.targets[name].comparisons


def test_one_match_cannot_be_evaluated() -> None:
    with pytest.raises(ValueError, match="at least two matches"):
        evaluate(corpus({"A": "metrica"}), SMALL)


def test_write_result_writes_every_file(tmp_path: Path) -> None:
    result = evaluate(corpus(), SMALL)

    written = write_result(result, tmp_path / "out")
    with (tmp_path / "out" / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    record = json.loads((tmp_path / "out" / "run.json").read_text())

    assert [p.name for p in written] == [
        "scores.csv",
        "comparisons.csv",
        "calibration.png",
        "run.json",
    ]
    assert len(rows) == 3 * 2 * 2  # targets x k values x (base rate, ball)
    assert {r["k"] for r in rows if r["method"] == BASE} == {""}
    assert (tmp_path / "out" / "calibration.png").read_bytes()[:4] == b"\x89PNG"
    assert record["config"]["methods"] == ["ball"]
    assert record["corpus"]["situations"] == 24
    assert record["corpus"]["matches"] == {"metrica": ["A", "B"], "idsse": ["C"]}


def test_no_calibration_figure_without_the_final_third_target(tmp_path: Path) -> None:
    config = EvaluationConfig(
        methods=(BALL,),
        classifiers=(),
        targets=("next_action",),
        k=3,
        k_grid=(3,),
        max_neighbours=6,
    )
    result = evaluate(corpus(), config)

    names = [p.name for p in write_result(result, tmp_path)]

    assert "calibration.png" not in names


def test_planned_comparisons_include_ball_and_ablations() -> None:
    scored = dict(evaluate(corpus(), SMALL).targets["final_third"].by_k[3])
    for name in ("multi_agent", INTERACTION, "interaction_no_pressure"):
        scored[name] = scored[BALL]  # stand-ins: only which comparisons are planned is tested

    planned = {(c.method, c.baseline) for c in comparisons(scored, n_resamples=10)}

    assert planned == {
        (BALL, BASE),
        ("multi_agent", BASE),
        (INTERACTION, BASE),
        ("interaction_no_pressure", BASE),
        ("multi_agent", BALL),
        (INTERACTION, BALL),
        ("interaction_no_pressure", BALL),
        ("interaction_no_pressure", INTERACTION),
    }


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (BootstrapInterval(-0.1, -0.2, -0.01, 10), "better"),
        (BootstrapInterval(0.1, 0.01, 0.2, 10), "worse"),
        (BootstrapInterval(0.0, -0.1, 0.1, 10), "no clear difference"),
    ],
)
def test_verdict_reads_the_interval(interval: BootstrapInterval, expected: str) -> None:
    found = verdict(interval)

    assert found == expected


def test_text_tables_name_every_method() -> None:
    target_result = evaluate(corpus(), SMALL).targets["next_action"]

    table = format_table(target_result.target, target_result.by_k, 3)
    comparison_table = format_comparisons(target_result.comparisons)

    assert "== next_action" in table and BASE in table and BALL in table
    assert "Brier diff" in comparison_table
