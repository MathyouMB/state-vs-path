import numpy as np

from evaluation import EvaluationConfig, EvaluationResult, Scored, TargetResult
from evaluation.protocol import Forecasts
from situation_corpus import EvaluationCorpus, Target
from visualization import evaluation_calibration

NO_SITUATIONS = EvaluationCorpus((), {}, {}, {}, {})


def scored(p_yes: list[float], happened: list[int]) -> Scored:
    """Forecasts of "yes" with these probabilities, and whether it happened."""

    keys = tuple(("M", str(i)) for i in range(len(p_yes)))
    probs = np.column_stack([1 - np.array(p_yes), p_yes])
    not_drawn = np.zeros(len(p_yes))
    return Scored(Forecasts(keys, probs, np.array(happened)), brier=not_drawn, log_loss=not_drawn)


def test_each_method_has_a_reliability_diagram_at_the_primary_k() -> None:
    at_primary_k = {
        "base rate": scored([0.45, 0.45], [0, 1]),
        "end_state": scored([0.25, 0.25, 0.75, 0.75], [0, 1, 1, 1]),
    }
    at_another_k = {"base rate": scored([0.95], [1]), "end_state": scored([0.95], [1])}
    final_third = TargetResult(
        Target("final_third", ("no", "yes"), {}), {3: at_primary_k, 5: at_another_k}, []
    )
    config = EvaluationConfig(k=3, k_grid=(3, 5))
    result = EvaluationResult(config, NO_SITUATIONS, {"final_third": final_third})

    figure = evaluation_calibration(result)

    assert figure is not None
    curves = {ax.get_title(loc="left"): ax.get_lines()[-1].get_xydata() for ax in figure.axes}
    assert list(curves) == ["base rate", "end state"]
    np.testing.assert_allclose(curves["base rate"], [[0.45, 0.5]])  # forecast, observed
    np.testing.assert_allclose(curves["end state"], [[0.25, 0.5], [0.75, 1.0]])
    assert "final third (k = 3)" in figure.get_suptitle()


def test_without_the_final_third_target_there_is_no_figure() -> None:
    result = EvaluationResult(EvaluationConfig(targets=("next_action",)), NO_SITUATIONS, {})

    figure = evaluation_calibration(result)

    assert figure is None
