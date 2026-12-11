from evaluation import (
    AccuracyLatency,
    Answer,
    ComparisonRow,
    HybridWeights,
    LatencyRow,
    MethodSummary,
    ScoreRow,
    answers,
    method_summaries,
)
from visualization import report_figures


def summaries() -> list[MethodSummary]:
    rows = [
        ScoreRow(target, method, k, 10, brier, 0.7)
        for target in ("next_action", "final_third")
        for method, k, brier in (
            ("base_rate", None, 0.5),
            ("ball", 20, 0.4),
            ("end_state", 20, 0.35),
        )
    ]
    return method_summaries(rows, 20)


def answered() -> list[Answer]:
    return answers(
        [
            ComparisonRow(
                "final_third", "brier", "end_state_dtw", "end_state_per_fold", 0.01, 0.0, 0.02
            ),
            ComparisonRow("final_third", "brier", "multi_agent", "ball", -0.01, -0.02, -0.005),
        ]
    )


def test_every_figure_is_drawn_when_its_data_is_there() -> None:
    points = [AccuracyLatency("ball", 0.1, 0.0, 10_000, 2.4)]
    latencies = [LatencyRow("ball", 10_000, 2.4, 3.0, 1.0, 10, 12)]
    weights = HybridWeights({1.0: 3}, 1.0, (7.5, 8.0), {0.5: 0.41, 1.0: 0.40})

    figures = report_figures(summaries(), answered(), points, latencies, weights)

    assert set(figures) == {
        "accuracy_by_method",
        "isolated_differences",
        "accuracy_vs_latency",
        "latency_vs_corpus_size",
        "hybrid_weights",
    }
    differences = figures["isolated_differences"].axes[0]
    assert [label.get_text() for label in differences.get_yticklabels()] == [
        "end state dtw vs end state per fold: final third",
        "multi agent vs ball: final third",
    ]


def test_without_comparisons_latencies_or_a_hybrid_only_accuracy_is_drawn() -> None:
    figures = report_figures(summaries(), [], [], [], None)

    assert set(figures) == {"accuracy_by_method"}
