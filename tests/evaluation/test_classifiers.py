from collections import Counter

import numpy as np
import pytest

from evaluation.classifiers import (
    GRADIENT_BOOSTING,
    SUMMARY_BLOCKS,
    GradientBoostingConfig,
    classifier_forecasts,
    fold_probabilities,
    situation_features,
    summary_blocks,
    summary_features,
)
from evaluation.corpus import EvaluationCorpus
from evaluation.methods import BALL
from evaluation.protocol import Target, base_rate_forecasts
from evaluation.report import BASE
from evaluation.run import EvaluationConfig, evaluate
from evaluation.targets import TARGET_NAMES
from soccer_situation_domain.events import NextAction, PossessionEnd, SituationOutcome
from soccer_situation_domain.situation import Situation, situation_key
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

NAN = float("nan")
PLAYERS_PER_TEAM = 7
FRAMES = 10
ACTIONS, ENDS = list(NextAction), list(PossessionEnd)


def situation(match: str, i: int, rng: np.random.Generator) -> Situation:
    """A situation whose ball stays next to one home player, so a carrier is assigned."""

    home = rng.uniform([-50, -30], [50, 30], size=(PLAYERS_PER_TEAM, 2))
    away = rng.uniform([-50, -30], [50, 30], size=(PLAYERS_PER_TEAM, 2))
    drift = np.cumsum(rng.normal(scale=0.3, size=(FRAMES, 1, 2)), axis=0)
    home_frames, away_frames = home[None] + drift, away[None] - drift
    ball = home_frames[:, 1] + 0.5
    tracking = TrackingSequence(
        np.arange(FRAMES, dtype=np.float64) * FRAME_SECONDS, ball, home_frames, away_frames
    )
    return Situation(id=f"{match}-{i}", match_id=match, period=1, tracking=tracking)


def corpus(per_match: int = 12) -> EvaluationCorpus:
    datasets = {"A": "metrica", "B": "idsse", "C": "pff"}
    rng = np.random.default_rng(0)
    situations = tuple(situation(m, i, rng) for m in datasets for i in range(per_match))
    outcomes = {
        situation_key(s): SituationOutcome(
            next_action=ACTIONS[i % 4],
            possession_end=ENDS[(i // 2) % 4],
            reaches_final_third=bool(i % 3),
        )
        for i, s in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=situations,
        outcomes=outcomes,
        teams={situation_key(s): "Home" for s in situations},
        datasets=datasets,
        excluded_by_match={m: Counter() for m in datasets},
    )


def test_summary_is_block_means_then_the_last_frame() -> None:
    frames = np.arange(SUMMARY_BLOCKS * 2, dtype=np.float64)[:, None]
    assigned = np.ones(len(frames), dtype=bool)

    summary = summary_features(frames, assigned)

    block_means = [2 * b + 0.5 for b in range(SUMMARY_BLOCKS)]
    expected = [value for mean in block_means for value in (mean, 1.0)] + [frames[-1, 0], 1.0]
    np.testing.assert_allclose(summary, expected)


@pytest.mark.parametrize(("seconds", "blocks"), [(1.0, 1), (3.0, 3), (5.0, 5), (8.0, 8)])
def test_a_situation_is_summarised_in_one_second_blocks(seconds: float, blocks: int) -> None:
    frames = np.zeros((round(seconds / FRAME_SECONDS), 2))
    assigned = np.ones(len(frames), dtype=bool)

    summary = summary_features(frames, assigned, summary_blocks(seconds))

    assert summary.shape == ((blocks + 1) * 3,)


def test_undefined_frames_are_left_out_of_a_block_mean() -> None:
    frames = np.full((SUMMARY_BLOCKS * 2, 1), NAN)
    frames[0] = 4.0
    assigned = ~np.isnan(frames[:, 0])

    summary = summary_features(frames, assigned).reshape(SUMMARY_BLOCKS + 1, 2)

    assert summary[0].tolist() == [4.0, 0.5]
    assert np.isnan(summary[1:, 0]).all()
    assert summary[1:, 1].tolist() == [0.0] * SUMMARY_BLOCKS


def test_a_situation_shorter_than_the_blocks_is_rejected() -> None:
    frames = np.zeros((SUMMARY_BLOCKS - 1, 3))

    with pytest.raises(ValueError, match="at least"):
        summary_features(frames, np.ones(len(frames), dtype=bool))


def test_every_situation_gets_a_vector_of_the_same_length() -> None:
    evaluation_corpus = corpus()

    features = situation_features(evaluation_corpus)

    assert set(features) == {situation_key(s) for s in evaluation_corpus.situations}
    assert len({len(vector) for vector in features.values()}) == 1


def test_a_class_missing_from_training_gets_the_prior() -> None:
    rng = np.random.default_rng(0)
    training = rng.normal(size=(40, 3))
    labels = np.array([0, 2] * 20, dtype=np.int64)
    prior = np.array([0.45, 0.1, 0.45])

    probs = fold_probabilities(training, labels, training[:5], prior, GradientBoostingConfig())

    np.testing.assert_allclose(probs[:, 1], 0.1)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert (probs > 0).all()


def test_a_single_training_class_takes_everything_the_prior_leaves() -> None:
    training = np.zeros((10, 2))
    labels = np.zeros(10, dtype=np.int64)
    prior = np.array([0.8, 0.2])

    probs = fold_probabilities(training, labels, training[:3], prior, GradientBoostingConfig())

    np.testing.assert_allclose(probs, [[0.8, 0.2]] * 3)


def test_forecasts_cover_the_base_rate_queries_in_order() -> None:
    evaluation_corpus = corpus()
    keys = [situation_key(s) for s in evaluation_corpus.situations]
    labels: dict[tuple[str, str], int | None] = {k: i % 2 for i, k in enumerate(keys)}
    labels[keys[3]] = None
    target = Target("final_third", ("no", "yes"), labels)

    forecasts = classifier_forecasts(
        target, keys, situation_features(evaluation_corpus), GradientBoostingConfig()
    )

    assert forecasts.keys == base_rate_forecasts(target, keys).keys
    np.testing.assert_allclose(forecasts.probs.sum(axis=1), 1.0)


def test_a_match_never_informs_its_own_forecasts() -> None:
    evaluation_corpus = corpus()
    keys = [situation_key(s) for s in evaluation_corpus.situations]
    features = situation_features(evaluation_corpus)
    labels = {k: i % 2 for i, k in enumerate(keys)}
    flipped = {k: 1 - v if k[0] == "A" else v for k, v in labels.items()}

    original = classifier_forecasts(
        Target("final_third", ("no", "yes"), labels), keys, features, GradientBoostingConfig()
    )
    changed = classifier_forecasts(
        Target("final_third", ("no", "yes"), flipped), keys, features, GradientBoostingConfig()
    )

    in_a = [i for i, k in enumerate(original.keys) if k[0] == "A"]
    np.testing.assert_array_equal(original.probs[in_a], changed.probs[in_a])


CONFIG = EvaluationConfig(methods=(BALL,), k=3, k_grid=(1, 3), max_neighbours=6, workers=1)


def test_the_classifier_is_scored_and_compared_alongside_retrieval() -> None:
    result = evaluate(corpus(), CONFIG)

    assert set(result.classifier_seconds) == {GRADIENT_BOOSTING}
    for target_result in result.targets.values():
        by_k = target_result.by_k
        assert list(by_k[3]) == [BASE, BALL, GRADIENT_BOOSTING]
        assert by_k[1][GRADIENT_BOOSTING] is by_k[3][GRADIENT_BOOSTING]
        assert {(c.method, c.baseline) for c in target_result.comparisons} == {
            (BALL, BASE),
            (GRADIENT_BOOSTING, BASE),
            (GRADIENT_BOOSTING, BALL),
            (BALL, GRADIENT_BOOSTING),
        }
    assert set(result.targets) == set(TARGET_NAMES)


def test_the_classifier_is_deterministic() -> None:
    first, second = evaluate(corpus(), CONFIG), evaluate(corpus(), CONFIG)

    for name in TARGET_NAMES:
        np.testing.assert_array_equal(
            first.targets[name].by_k[3][GRADIENT_BOOSTING].forecasts.probs,
            second.targets[name].by_k[3][GRADIENT_BOOSTING].forecasts.probs,
        )


def test_unknown_classifiers_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown classifiers"):
        EvaluationConfig(classifiers=("random_forest",))
