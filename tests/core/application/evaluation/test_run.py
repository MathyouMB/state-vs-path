from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from distance_similarity_functions import (
    DEFAULT_WINDOW_FRAMES,
    NAMED_SPECS,
    Dtw,
    DtwDistance,
    distance_from_spec,
    spec_to_mapping,
    spec_with,
)
from evaluation import (
    BASE,
    METHODS,
    BootstrapInterval,
    EvaluationConfig,
    MatchSelection,
    evaluate,
    format_comparisons,
    format_table,
    paired_match_bootstrap,
    runs_required,
)
from evaluation.methods import ABLATIONS, BALL, END_STATE, INTERACTION, Method
from evaluation.report import comparisons, verdict
from evaluation.run import WITHOUT_SOCCERTRACK
from situation_corpus import TARGET_NAMES, EvaluationCorpus
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)

ACTIONS, ENDS = list(NextAction), list(PossessionEnd)
DTW_DISTANCES = (DtwDistance,)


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
        (lambda: EvaluationConfig(band_seconds={"ball": -0.04}), "ball takes 0 or more"),
        (lambda: EvaluationConfig(band_seconds={"ball": float("nan")}), "ball takes 0 or more"),
        (lambda: EvaluationConfig(band_seconds={"end_state": 0.0}), "end_state has no DTW band"),
        (lambda: EvaluationConfig(band_seconds={"play2vec": 0.0}), "play2vec has no DTW band"),
        (lambda: EvaluationConfig(band_seconds={"dtw": 0.0}), "not one of this run's methods"),
        (lambda: EvaluationConfig(matches=cast(MatchSelection, "training")), "unknown matches"),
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

    lengths = {name: build({}, 25, None) for name, build in fixed.items()}

    assert lengths.pop(END_STATE) == distance_from_spec(
        spec_with(NAMED_SPECS["end_state"], state_frames=25), {}, cache=True
    )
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


def test_each_dtw_distance_takes_its_band_and_keeps_the_default_without_one() -> None:
    fixed = {name: method.distance for name, method in METHODS.items() if method.distance}
    fixed.pop(END_STATE)

    aligned = {name: build({}, None, 0) for name, build in fixed.items()}
    default = {name: build({}, None, None) for name, build in fixed.items()}

    for name in fixed:
        assert aligned[name].window == 0, name
        assert default[name].window == DEFAULT_WINDOW_FRAMES, name


def test_band_seconds_are_per_method_and_rounded_to_frames() -> None:
    config = EvaluationConfig(band_seconds={"ball": 0.0, "interaction": 0.2})

    bands = {method: config.band_frames(method) for method in ("ball", "interaction", "end_state")}

    assert bands == {"ball": 0, "interaction": 5, "end_state": None}


def test_a_band_of_zero_changes_the_methods_scores_and_not_the_base_rate() -> None:
    whole = evaluate(corpus(), SMALL)

    aligned = evaluate(corpus(), replace(SMALL, band_seconds={BALL: 0.0}))

    changed = []
    for name in TARGET_NAMES:
        before, after = whole.targets[name].by_k[3], aligned.targets[name].by_k[3]
        np.testing.assert_array_equal(before[BASE].brier, after[BASE].brier)
        changed.append(not np.array_equal(before[BALL].brier, after[BALL].brier))
    assert any(changed)


def test_end_state_refuses_a_band() -> None:
    with pytest.raises(ValueError, match="has no DTW band"):
        METHODS[END_STATE].rank(corpus(), max_neighbours=6, band_frames=0)


def test_a_learned_method_always_reads_the_whole_situation() -> None:
    with pytest.raises(ValueError, match="play2vec always reads"):
        METHODS["play2vec"].rank(corpus(), max_neighbours=6, last_frames=5)


def test_a_method_is_either_fixed_or_learned() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Method("broken")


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


def test_comparisons_resample_whole_matches() -> None:
    scored = evaluate(corpus(), SMALL).targets["final_third"].by_k[3]
    method, base = scored[BALL], scored[BASE]
    matches = [match for match, _ in base.forecasts.keys]

    compared = comparisons(scored, n_resamples=200, seed=4)

    brier = next(c for c in compared if (c.metric, c.method) == ("brier", BALL))
    assert brier.interval == paired_match_bootstrap(
        method.brier, base.brier, matches, n_resamples=200, seed=4
    )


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


def test_every_named_distance_is_a_method_by_its_specs_name() -> None:
    specs = {name: method.spec for name, method in METHODS.items() if method.spec is not None}

    assert all(spec.name == name for name, spec in specs.items())
    assert set(specs) == set(METHODS) - {"play2vec"}


def test_a_distance_spec_is_a_method_under_its_own_name() -> None:
    renamed = spec_to_mapping(replace(NAMED_SPECS["ball"], name="my_ball"))
    config = replace(SMALL, methods=(BALL, "my_ball"), distance_specs=(renamed,))

    result = evaluate(corpus(), config)

    for name in TARGET_NAMES:
        scored = result.targets[name].by_k[3]
        np.testing.assert_array_equal(scored["my_ball"].brier, scored[BALL].brier)


@pytest.mark.parametrize(
    "names", [("ball",), ("mine", "mine")], ids=["a built-in name", "the same name twice"]
)
def test_each_distance_spec_needs_a_name_of_its_own(names: tuple[str, ...]) -> None:
    specs = tuple(spec_to_mapping(replace(NAMED_SPECS["ball"], name=name)) for name in names)

    with pytest.raises(ValueError, match="a name of its own"):
        EvaluationConfig(methods=(BALL,), distance_specs=specs)


def test_a_distance_spec_must_be_valid() -> None:
    bad = spec_to_mapping(replace(NAMED_SPECS["ball"], name="mine"))
    bad["groups"] = [{"group": "ball_place", "weight": 1, "features": {}}]

    with pytest.raises(ValueError, match="unknown feature group 'ball_place'"):
        EvaluationConfig(distance_specs=(bad,))


def test_an_end_state_spec_refuses_a_band_and_takes_last_seconds() -> None:
    mine = spec_to_mapping(replace(NAMED_SPECS["end_state"], name="mine"))

    config = EvaluationConfig(methods=("mine",), distance_specs=(mine,), last_seconds={"mine": 1})

    assert config.last_frames("mine") == 25
    with pytest.raises(ValueError, match="has no DTW band"):
        replace(config, band_seconds={"mine": 0.2})


def test_last_frames_in_a_config_is_the_same_as_last_seconds() -> None:
    two_frames = replace(NAMED_SPECS["ball"], name="ball_end", time=Dtw(last_frames=2))
    config = replace(SMALL, methods=("ball_end",), distance_specs=(spec_to_mapping(two_frames),))

    from_config = evaluate(corpus(), config)
    from_option = evaluate(corpus(), replace(SMALL, last_seconds={BALL: 0.08}))

    for name in TARGET_NAMES:
        np.testing.assert_array_equal(
            from_config.targets[name].by_k[3]["ball_end"].brier,
            from_option.targets[name].by_k[3][BALL].brier,
        )
