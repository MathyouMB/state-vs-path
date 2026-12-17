from collections import Counter

import numpy as np
import pytest

from distance_similarity_functions import FeatureTable, distance_from_spec
from evaluation import (
    FINAL_FRAME_GROUPS,
    INSTANTANEOUS_STATE,
    TEMPORAL_CONFIGURATIONS,
    ConfigScores,
    TargetScores,
    ablation_config,
    base_rate_scores,
    corpus_feature_table,
    cross_match_rankings,
    feature_differences,
    gain_differences,
    mean_brier_gain,
    same_population,
    score_config,
    scores_from_rankings,
    selection_score,
    selection_score_difference,
    summaries,
    undefined_situations,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever
from situation_corpus import TARGET_NAMES, EvaluationCorpus
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)

CURRENT = TEMPORAL_CONFIGURATIONS["current_state"]
TRAJECTORY = TEMPORAL_CONFIGURATIONS["trajectory"]
FRAMES = 30
MATCHES = ("A", "B", "C", "D")
PER_MATCH = 8


def team(rng: np.random.Generator, keeper_x: float) -> np.ndarray:
    start = np.column_stack([rng.uniform(-30, 30, 10), rng.uniform(-30, 30, 10)])
    walk = np.cumsum(rng.normal(scale=0.2, size=(FRAMES, 10, 2)), axis=0)
    keeper = np.tile([keeper_x, 0.0], (FRAMES, 1, 1))
    return np.concatenate([keeper, start[None] + walk], axis=1)


def situation(match: str, index: int, rng: np.random.Generator) -> Situation:
    home, away = team(rng, -50.0), team(rng, 50.0)
    ball = home[:, 2] + np.linspace(0.5, 6.0, FRAMES)[:, None]
    seq = TrackingSequence(np.arange(FRAMES, dtype=np.float64) * 0.04, ball, home, away)
    return Situation(f"{match}-{index}", match, 1, seq)


def corpus() -> EvaluationCorpus:
    rng = np.random.default_rng(0)
    situations = tuple(
        situation(match, index, rng) for match in MATCHES for index in range(PER_MATCH)
    )
    actions, ends = list(NextAction), list(PossessionEnd)
    outcomes = {
        situation_key(item): SituationOutcome(
            next_action=actions[index % 4],
            possession_end=ends[(index // 2) % 4],
            reaches_final_third=bool(index % 3),
        )
        for index, item in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=situations,
        outcomes=outcomes,
        teams={situation_key(item): "Home" for item in situations},
        datasets=dict.fromkeys(MATCHES, "metrica"),
        excluded_by_match={match: Counter() for match in MATCHES},
    )


def scores(brier: list[float], base: list[float], matches: list[str] | None = None) -> ConfigScores:
    """The same per-situation scores on every target."""

    matches = matches or [f"m{index}" for index in range(len(brier))]
    keys = tuple((match, str(index)) for index, match in enumerate(matches))
    by_target = {
        target: TargetScores(
            keys, np.array(brier), np.array(brier) + 0.1, np.array(base), np.array(base) + 0.1
        )
        for target in TARGET_NAMES
    }
    return ConfigScores(by_target)


def test_summaries_give_gains_and_skill() -> None:
    scored = scores([0.3, 0.5], [0.5, 0.5])

    summary = summaries(scored)

    assert [item.target for item in summary] == list(TARGET_NAMES)
    assert summary[0].brier == pytest.approx(0.4)
    assert summary[0].brier_gain == pytest.approx(0.1)
    assert summary[0].log_loss_gain == pytest.approx(0.1)
    assert summary[0].brier_skill == pytest.approx(0.2)
    assert selection_score(scored) == pytest.approx(0.2)
    assert mean_brier_gain(scored) == pytest.approx(0.1)


def test_a_base_rate_without_error_leaves_the_skill_undefined() -> None:
    with pytest.raises(ValueError, match="base rate's Brier score is 0"):
        summaries(scores([0.0, 0.0], [0.0, 0.0]))


def test_a_gain_difference_is_positive_when_the_first_forecasts_better() -> None:
    better, worse = scores([0.2, 0.3, 0.2, 0.3], [0.5] * 4), scores([0.4, 0.5, 0.4, 0.5], [0.5] * 4)

    differences = gain_differences(better, worse, n_resamples=200)

    assert {difference.metric for difference in differences} == {"brier", "log_loss"}
    assert all(difference.interval.mean == pytest.approx(0.2) for difference in differences)
    assert all(difference.interval.low > 0 for difference in differences)


def test_the_selection_score_difference_resamples_matches() -> None:
    matches = ["x", "x", "y", "y", "z", "z"]
    a = scores([0.2, 0.3, 0.3, 0.4, 0.2, 0.3], [0.5] * 6, matches)
    b = scores([0.3, 0.3, 0.3, 0.4, 0.3, 0.3], [0.5] * 6, matches)

    interval = selection_score_difference(a, b, n_resamples=300)

    assert interval.mean == pytest.approx(selection_score(a) - selection_score(b))
    assert interval.low <= interval.mean <= interval.high
    assert interval.n_resamples == 300


def test_scores_on_different_situations_are_not_compared() -> None:
    a, b = scores([0.2, 0.3], [0.5, 0.5]), scores([0.2, 0.3], [0.5, 0.5], ["p", "q"])

    with pytest.raises(ValueError, match="different situations"):
        gain_differences(a, b)


def test_a_config_whose_groups_are_all_undefined_somewhere_is_unsupported() -> None:
    names = ("ball_x", "ball_y", "pressure")
    table = FeatureTable(
        names,
        {
            ("M", "with_carrier"): np.array([[1.0, 2.0, 3.0]]),
            ("M", "without_carrier"): np.array([[1.0, 2.0, np.nan]]),
        },
    )

    alone = undefined_situations(ablation_config(["defensive_pressure"], CURRENT).spec(), table)
    with_ball = undefined_situations(
        ablation_config(["ball_position", "defensive_pressure"], CURRENT).spec(), table
    )

    assert alone == [("M", "without_carrier")]
    assert with_ball == []


def test_a_trajectory_is_unsupported_if_any_frame_has_no_defined_group() -> None:
    table = FeatureTable(
        ("ball_velocity_x", "ball_velocity_y", "ball_speed"),
        {("M", "s"): np.array([[np.nan] * 3, [1.0, 1.0, 1.4]])},
    )

    undefined = undefined_situations(ablation_config(["ball_motion"], TRAJECTORY).spec(), table)

    assert undefined == [("M", "s")]


def test_scoring_from_the_table_matches_the_standard_distance() -> None:
    evaluation_corpus = corpus()
    table = corpus_feature_table(evaluation_corpus)
    spec = ablation_config(
        ["ball_position", "team_extent", "carrier_status", "ball_motion"], TRAJECTORY
    ).spec()
    standard = distance_from_spec(spec, evaluation_corpus.teams, cache=True)

    from_table = score_config(spec, evaluation_corpus, table, BruteForceRetriever())
    rankings = cross_match_rankings(
        list(evaluation_corpus.situations), standard, BruteForceRetriever(), 60
    )
    expected = scores_from_rankings(rankings, evaluation_corpus)

    for target in TARGET_NAMES:
        np.testing.assert_array_equal(
            from_table.by_target[target].brier, expected.by_target[target].brier
        )
    assert same_population([from_table, expected])
    assert from_table.situations == len(evaluation_corpus.situations)


def test_the_table_holds_every_feature_over_every_frame() -> None:
    evaluation_corpus = corpus()

    table = corpus_feature_table(evaluation_corpus)

    assert len(table.names) == 76
    assert "carrier_assigned" in table.names
    assert {rows.shape for rows in table.values.values()} == {(FRAMES, 76)}
    assert list(table.values) == [situation_key(item) for item in evaluation_corpus.situations]


def test_the_final_frame_table_holds_one_row_per_situation() -> None:
    evaluation_corpus = corpus()

    table = corpus_feature_table(evaluation_corpus, spec=FINAL_FRAME_GROUPS)

    assert table.names == FINAL_FRAME_GROUPS.feature_names
    assert {rows.shape for rows in table.values.values()} == {(1, len(table.names))}


def test_scoring_from_the_final_frame_table_matches_its_distance() -> None:
    evaluation_corpus = corpus()
    table = corpus_feature_table(evaluation_corpus, spec=FINAL_FRAME_GROUPS)
    spec = ablation_config(
        ["ball_position", "team_extent", "carrier_status"], INSTANTANEOUS_STATE
    ).spec()
    standard = distance_from_spec(spec, evaluation_corpus.teams, cache=True)

    from_table = score_config(spec, evaluation_corpus, table, BruteForceRetriever())
    rankings = cross_match_rankings(
        list(evaluation_corpus.situations), standard, BruteForceRetriever(), 60
    )
    expected = scores_from_rankings(rankings, evaluation_corpus)

    for target in TARGET_NAMES:
        np.testing.assert_array_equal(
            from_table.by_target[target].brier, expected.by_target[target].brier
        )


def test_feature_differences_count_the_situations_whose_final_value_moves() -> None:
    names = ("ball_x", "carrier_assigned")
    first = FeatureTable(
        names,
        {("M", "a"): np.array([[9.0, 9.0], [1.0, np.nan]]), ("M", "b"): np.array([[2.0, 1.0]])},
    )
    second = FeatureTable(
        names, {("M", "a"): np.array([[1.0, np.nan]]), ("M", "b"): np.array([[2.5, 1.0]])}
    )

    differences = feature_differences(first, second, names)

    assert [(item.feature, item.differing, item.largest) for item in differences] == [
        ("ball_x", 1, 0.5),
        ("carrier_assigned", 0, 0.0),
    ]
    assert differences[0].situations == 2


def test_the_base_rate_has_no_skill_over_itself() -> None:
    scored = scores([0.3, 0.5], [0.5, 0.4])

    base = base_rate_scores(scored)

    assert selection_score(base) == 0.0
    assert [summary.brier for summary in summaries(base)] == [0.45] * 3
