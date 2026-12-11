import pytest

from evaluation import (
    QUESTIONS,
    ComparisonRow,
    FoldParameterRow,
    LatencyRow,
    ScoreRow,
    accuracy_latency,
    answers,
    hybrid_weights,
    method_summaries,
)

TARGETS = ("next_action", "final_third")


def scores() -> list[ScoreRow]:
    """Base rate 0.5 on both targets; ball 0.4 and 0.3; end state 0.38 and 0.27 at k = 20,
    and worse at k = 5."""

    rows = []
    for target, base, ball, end_state in (
        ("next_action", 0.5, 0.4, 0.38),
        ("final_third", 0.5, 0.3, 0.27),
    ):
        rows.append(ScoreRow(target, "base_rate", None, 100, base, 0.9))
        rows.append(ScoreRow(target, "ball", 20, 100, ball, 0.8))
        rows.append(ScoreRow(target, "ball", 5, 100, ball + 0.1, 0.9))
        rows.append(ScoreRow(target, "end_state", 20, 100, end_state, 0.72))
    return rows


def comparison(
    method: str, baseline: str, low: float, high: float, metric: str = "brier"
) -> ComparisonRow:
    return ComparisonRow("final_third", metric, method, baseline, (low + high) / 2, low, high)


def test_summaries_average_the_targets_at_k_and_compare_with_ball() -> None:
    summaries = {s.method: s for s in method_summaries(scores(), 20)}

    end_state = summaries["end_state"]

    assert list(summaries) == ["base_rate", "ball", "end_state"]
    assert end_state.brier == {"next_action": 0.38, "final_third": 0.27}
    assert end_state.mean_brier == pytest.approx(0.325)
    assert end_state.brier_gain == pytest.approx(0.5 - 0.325)
    assert end_state.brier_improvement_over_ball == pytest.approx((0.35 - 0.325) / 0.35)
    assert end_state.log_loss_improvement_over_ball == pytest.approx((0.8 - 0.72) / 0.8)
    assert summaries["ball"].brier_improvement_over_ball == 0.0
    assert end_state.ranking_ms_per_query is None


def test_ranking_time_per_query_is_processor_time() -> None:
    summaries = method_summaries(scores(), 20, {"end_state": 10.0}, situations=100, workers=4)

    end_state = next(s for s in summaries if s.method == "end_state")

    assert end_state.ranking_ms_per_query == pytest.approx(10.0 * 4 / 100 * 1000)


def test_without_ball_there_is_no_improvement_over_it() -> None:
    without_ball = [row for row in scores() if row.method != "ball"]

    summaries = method_summaries(without_ball, 20)

    assert all(s.brier_improvement_over_ball is None for s in summaries)


def test_answers_pick_each_questions_comparison_for_the_metric() -> None:
    rows = [
        comparison("end_state_dtw", "end_state_per_fold", 0.01, 0.03),
        comparison("end_state_dtw", "end_state_per_fold", 0.01, 0.03, metric="log_loss"),
        comparison("multi_agent", "ball", -0.02, -0.01),
        comparison("end_state", "ball", -0.03, -0.02),  # answers no question
    ]

    answered = answers(rows)

    assert [(a.comparison.method, a.comparison.baseline) for a in answered] == [
        ("multi_agent", "ball"),
        ("end_state_dtw", "end_state_per_fold"),
    ]
    assert [a.comparison.verdict for a in answered] == ["better", "worse"]
    assert answered[1].question.isolates == "temporal alignment"


def test_every_question_compares_two_different_methods() -> None:
    pairs = [(q.method, q.baseline) for q in QUESTIONS]

    assert all(method != baseline for method, baseline in pairs)
    assert len(set(pairs)) == len(pairs)


def test_a_comparison_whose_interval_spans_zero_is_unclear() -> None:
    row = comparison("interaction", "multi_agent", -0.01, 0.01)

    assert row.verdict == "no clear difference"


def test_hybrid_weights_count_the_choices_and_average_the_validation() -> None:
    rows = []
    for match, weight, score_at_half in (("A", 0.5, 0.40), ("B", 0.5, 0.42), ("C", 1.0, 0.44)):
        rows += [
            FoldParameterRow("end_state_hybrid", match, "end_state_weight", weight),
            FoldParameterRow("end_state_hybrid", match, "end_state_spread", 2.0),
            FoldParameterRow("end_state_hybrid", match, "dtw_spread", 3.0),
            FoldParameterRow("end_state_hybrid", match, "validation_brier:0.5", score_at_half),
            FoldParameterRow("end_state_hybrid", match, "validation_brier:1", 0.5),
        ]
    rows.append(FoldParameterRow("end_state_dtw", "A", "scale:ball_x", 23.0))

    weights = hybrid_weights(rows)

    assert weights is not None
    assert weights.chosen == {0.5: 2, 1.0: 1}
    assert weights.median_weight == 0.5
    assert weights.median_spreads == (2.0, 3.0)
    assert weights.validation_brier == pytest.approx({0.5: 0.42, 1.0: 0.5})


def test_no_hybrid_rows_means_no_hybrid_weights() -> None:
    weights = hybrid_weights([FoldParameterRow("end_state_dtw", "A", "scale:ball_x", 23.0)])

    assert weights is None


def test_accuracy_latency_joins_the_methods_measured_at_the_size() -> None:
    summaries = method_summaries(scores(), 20)
    latencies = [
        LatencyRow("end_state", 10_000, 1.8, 2.0, 10.0, 3_000_000, 12),
        LatencyRow("end_state", 100_000, 3.1, 3.5, 100.0, 30_000_000, 12),
        LatencyRow("ball", 100_000, 6.3, 7.0, 12.0, 200_000_000, 12),
    ]

    points = accuracy_latency(summaries, latencies, 10_000)

    assert [(p.method, p.latency_ms_median) for p in points] == [("end_state", 1.8)]
