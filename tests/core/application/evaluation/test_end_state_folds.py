from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from distance_similarity_functions import (
    EndStateDistance,
    EndStateDTWDistance,
    EndStateHybridDistance,
    HybridWeighting,
    fit_scaling,
    raw_state_sequences,
)
from evaluation import METHODS, EvaluationConfig, evaluate, per_fold_rankings
from evaluation.end_state_folds import (
    HYBRID_WEIGHTS,
    EndStateFoldFitter,
    EndStateHybridFitter,
    ValidatedHybrid,
    fold_scaling,
    validate_weighting,
    validation_brier,
    validation_parts,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever
from situation_corpus import TARGET_NAMES, EvaluationCorpus, Target, targets
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)

FRAMES = 16
MATCHES = ("A", "B", "C")
PER_MATCH = 5
HOME = np.array(
    [[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]], dtype=float
)
AWAY = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]], float)


def situation(match: str, i: int, rng: np.random.Generator, spread: float) -> Situation:
    """Both teams shifted and moving; the ball near the carrier or up to 8 m from him, and one
    defender anywhere near the ball, so that every end-state feature varies."""

    offset = rng.normal(0, 5 * spread, 2)
    home = HOME[None] + offset + np.cumsum(rng.normal(0, 0.4, (FRAMES, len(HOME), 2)), axis=0)
    away = AWAY[None] + offset + np.cumsum(rng.normal(0, 0.4, (FRAMES, len(AWAY), 2)), axis=0)
    away[:, 1] += rng.uniform(-6, 6, 2)
    ball = home[:, 1] + rng.uniform(-8, 8, 2) * rng.integers(0, 2) + rng.normal(0, 0.3, (FRAMES, 2))
    tracking = TrackingSequence(np.arange(FRAMES) * 0.04, ball, home, away)
    return Situation(f"{match}-{i}", match, 1, tracking)


def corpus(seed: int = 0) -> EvaluationCorpus:
    """Three matches of moving teams, each spread more widely than the last, with outcomes."""

    rng = np.random.default_rng(seed)
    situations = tuple(
        situation(match, i, rng, spread=1 + m)
        for m, match in enumerate(MATCHES)
        for i in range(PER_MATCH)
    )
    actions, ends = list(NextAction), list(PossessionEnd)
    outcomes = {
        situation_key(s): SituationOutcome(actions[i % 4], ends[(i // 2) % 4], bool(i % 3))
        for i, s in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=situations,
        outcomes=outcomes,
        teams={situation_key(s): "Home" for s in situations},
        datasets=dict.fromkeys(MATCHES, "metrica"),
        excluded_by_match={match: Counter() for match in MATCHES},
    )


def training(situations: Sequence[Situation], held_out: str) -> list[Situation]:
    return [s for s in situations if s.match_id != held_out]


def hybrid_fitter(data: EvaluationCorpus, validation_queries: int) -> EndStateHybridFitter:
    sequences = raw_state_sequences(data.situations, data.teams)
    labelled = tuple(targets(data.outcomes, TARGET_NAMES))
    return EndStateHybridFitter(
        data.teams, sequences, labelled, validation_queries=validation_queries, k=3
    )


def fold_dtw(data: EvaluationCorpus, train: Sequence[Situation]) -> EndStateDTWDistance:
    sequences = raw_state_sequences(data.situations, data.teams)
    return EndStateDTWDistance(data.teams, fold_scaling(train, sequences), raw_sequences=sequences)


def test_fold_scaling_is_fitted_on_the_training_situations_end_states() -> None:
    data = corpus()
    sequences = raw_state_sequences(data.situations, data.teams)
    train = training(data.situations, "A")

    scaling = fold_scaling(train, sequences)

    expected = fit_scaling(np.array([sequences[situation_key(s)][-1] for s in train]))
    assert scaling == expected
    assert scaling != fold_scaling(training(data.situations, "C"), sequences)


def test_the_held_out_matchs_tracking_never_changes_its_folds_scaling() -> None:
    data, other = corpus(), corpus(seed=1)
    held_out_replaced = other.situations[:PER_MATCH] + data.situations[PER_MATCH:]

    original = fold_scaling(
        training(data.situations, "A"), raw_state_sequences(data.situations, data.teams)
    )
    replaced = fold_scaling(
        training(held_out_replaced, "A"), raw_state_sequences(held_out_replaced, data.teams)
    )

    assert replaced == original


def test_the_per_fold_end_state_is_end_state_with_the_folds_scaling() -> None:
    data = corpus()
    sequences = raw_state_sequences(data.situations, data.teams)
    train = training(data.situations, "B")
    query = data.situations[PER_MATCH]

    fitted = EndStateFoldFitter(data.teams, sequences, "end_state")(train)

    expected = EndStateDistance(data.teams, scaling=fold_scaling(train, sequences))
    np.testing.assert_array_equal(
        fitted.distances_to(query, train), expected.distances_to(query, train)
    )


def test_the_end_state_dtw_fit_uses_the_folds_scaling() -> None:
    data = corpus()
    sequences = raw_state_sequences(data.situations, data.teams)
    train = training(data.situations, "B")

    fitted = EndStateFoldFitter(data.teams, sequences, "end_state_dtw")(train)

    assert isinstance(fitted, EndStateDTWDistance)
    assert fitted.scaling == fold_scaling(train, sequences)


def test_validation_parts_are_each_validation_querys_distances_to_the_training_situations() -> None:
    data = corpus()
    train = training(data.situations, "C")
    dtw = fold_dtw(data, train)
    by_key = {situation_key(s): s for s in train}

    parts = validation_parts(dtw, train, queries=4, seed=0)

    assert parts.keys == tuple(sorted(by_key))
    assert len(parts.queries) == 4 and len(parts.end_state) == len(parts.dtw) == 2
    for row, query in enumerate(parts.queries):
        assert parts.own_match[row].tolist() == [key[0] == query[0] for key in parts.keys]
        others = [by_key[key] for key in parts.keys if key[0] != query[0]]
        mirror_invariant = np.minimum(parts.dtw[0][row], parts.dtw[1][row])
        np.testing.assert_array_equal(
            mirror_invariant[~parts.own_match[row]], dtw.distances_to(by_key[query], others)
        )


def test_validation_needs_two_training_matches() -> None:
    data = corpus()
    dtw = fold_dtw(data, data.situations)
    train = [s for s in data.situations if s.match_id == "A"]

    with pytest.raises(ValueError, match="at least two training matches"):
        validation_parts(dtw, train, queries=4, seed=0)


def test_each_validation_query_ranks_its_own_match_last() -> None:
    data = corpus()
    train = training(data.situations, "C")
    parts = validation_parts(fold_dtw(data, train), train, queries=len(train), seed=0)

    order = parts.nearest_first(HybridWeighting(0.5, *parts.spreads()))

    for row in range(len(parts.queries)):
        others = int((~parts.own_match[row]).sum())
        assert not parts.own_match[row][order[row][:others]].any()


def test_the_validation_score_reads_the_validation_queries_own_labels() -> None:
    data = corpus()
    train = training(data.situations, "C")
    parts = validation_parts(fold_dtw(data, train), train, queries=len(train), seed=0)
    order = parts.nearest_first(HybridWeighting(0.5, *parts.spreads()))
    final_third = targets(data.outcomes, ["final_third"])[0]
    one_flipped = dict(final_third.labels)
    one_flipped[parts.queries[0]] = 1 - (final_third.labels[parts.queries[0]] or 0)

    brier = validation_brier(final_third, parts, order, k=3, prior_strength=1.0)
    flipped = validation_brier(
        Target(final_third.name, final_third.classes, one_flipped), parts, order, 3, 1.0
    )

    assert 0.0 <= brier <= 2.0
    assert flipped != brier


def test_validate_weighting_picks_the_lowest_score_and_reports_every_weight() -> None:
    data = corpus()
    fitter = hybrid_fitter(data, 6)
    train = training(data.situations, "A")

    weighting, scores = validate_weighting(fold_dtw(data, train), train, fitter.targets, fitter)

    assert list(scores) == list(HYBRID_WEIGHTS)
    best = min(scores.values())
    assert weighting.end_state_weight == min(w for w, score in scores.items() if score == best)
    assert weighting.end_state_spread > 0 and weighting.dtw_spread > 0


def test_the_hybrid_fit_never_reads_the_held_out_matchs_labels() -> None:
    data = corpus()
    flipped = replace(
        data,
        outcomes={
            key: replace(outcome, reaches_final_third=not outcome.reaches_final_third)
            if key[0] == "A"
            else outcome
            for key, outcome in data.outcomes.items()
        },
    )

    original = hybrid_fitter(data, 8)(training(data.situations, "A"))
    held_out_flipped = hybrid_fitter(flipped, 8)(training(data.situations, "A"))
    training_flipped = hybrid_fitter(flipped, 8)(training(data.situations, "B"))

    assert original.fitted_parameters() == held_out_flipped.fitted_parameters()
    on_original = hybrid_fitter(data, 8)(training(data.situations, "B"))
    assert training_flipped.fitted_parameters() != on_original.fitted_parameters()


def test_a_validated_hybrid_scores_like_its_hybrid_and_reports_its_validation() -> None:
    data = corpus()
    fitted = hybrid_fitter(data, 6)(training(data.situations, "A"))
    query, candidates = data.situations[0], training(data.situations, "A")

    distances = fitted.distances_to(query, candidates)

    assert isinstance(fitted, ValidatedHybrid)
    assert isinstance(fitted.hybrid, EndStateHybridDistance)
    np.testing.assert_array_equal(distances, fitted.hybrid.distances_to(query, candidates))
    assert (fitted.lower_bounds_to(query, candidates) <= distances).all()
    parameters = fitted.fitted_parameters()
    assert {f"validation_brier:{w:g}" for w in HYBRID_WEIGHTS} <= set(parameters)
    assert parameters["end_state_weight"] in HYBRID_WEIGHTS


@pytest.mark.parametrize("workers", [1, 2])
def test_per_fold_rankings_of_the_hybrid_tell_each_folds_weight(workers: int) -> None:
    data = corpus()
    told: dict[str, dict[str, float]] = {}

    per_fold_rankings(
        data.situations,
        hybrid_fitter(data, 6),
        BruteForceRetriever(),
        6,
        workers=workers,
        on_fold=told.__setitem__,
    )

    assert set(told) == set(MATCHES)
    assert all("end_state_weight" in fitted for fitted in told.values())


def test_evaluate_runs_the_per_fold_end_states_and_keeps_what_they_fitted() -> None:
    names = ("end_state", "end_state_per_fold", "end_state_dtw", "end_state_hybrid")
    config = EvaluationConfig(
        methods=names, classifiers=(), k=3, k_grid=(3,), max_neighbours=6, bootstrap_resamples=20
    )

    result = evaluate(corpus(), config)

    assert all(METHODS[name].learned for name in names[1:])
    assert set(result.fold_parameters) == set(names[1:])
    assert set(result.fold_parameters["end_state_dtw"]) == set(MATCHES)
    assert "scale:ball_x" in result.fold_parameters["end_state_per_fold"]["A"]
    planned = {(c.method, c.baseline) for c in result.targets["final_third"].comparisons}
    assert ("end_state_dtw", "end_state_per_fold") in planned
