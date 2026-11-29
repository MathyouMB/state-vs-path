from dataclasses import replace

import numpy as np
import pytest

from distance_similarity_functions.base import (
    BatchDistanceFunction,
    DistanceFunction,
    GroupedCostDistance,
)
from distance_similarity_functions.dtw.banded import grouped_cost_dtw
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.mirror import mirrored_situation
from distance_similarity_functions.outcome_aware import (
    MIRROR_COLUMNS,
    MIRROR_EVEN_COLUMNS,
    OUTCOME_WEIGHT,
    STATE_NAMES,
    OutcomeAwareDistance,
    OutcomeAwareFitter,
    OutcomeLabels,
    OutcomeModel,
    model_inputs,
    precompute_states,
    state_features,
)
from evaluation.protocol import per_fold_rankings
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from soccer_situation_domain.situation import Situation, SituationKey, situation_key
from soccer_situation_domain.tracking import TrackingSequence

N = 20
BALL_X = STATE_NAMES.index("ball_x")


def players(rng: np.random.Generator, keeper_x: float) -> np.ndarray:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (N, 10, 2)), axis=0)
    return np.concatenate([np.tile([keeper_x, 0.0], (N, 1, 1)), outfield], axis=1)


def situation(seed: int, match: str = "M") -> Situation:
    rng = np.random.default_rng(seed)
    tracking = TrackingSequence(
        timestamps=np.arange(N, dtype=np.float64) * 0.04,
        ball=rng.uniform(-30, 30, 2) + np.cumsum(rng.normal(0, 0.5, (N, 2)), axis=0),
        home_players=players(rng, -48.0),
        away_players=players(rng, 48.0),
    )
    return Situation(id=f"s{seed:03d}", match_id=match, period=1, tracking=tracking)


def corpus(size: int = 40) -> list[Situation]:
    return [situation(seed) for seed in range(size)]


def teams(situations: list[Situation]) -> dict[SituationKey, str]:
    return {situation_key(s): "Home" for s in situations}


def ball_labels(situations: list[Situation]) -> list[OutcomeLabels]:
    """Two outcomes read off the ball's last position: its half, and its lane (one undefined)."""

    half = {situation_key(s): int(s.tracking.ball[-1, 0] > 0) for s in situations}
    lane: dict[SituationKey, int | None] = {
        situation_key(s): int(np.digitize(s.tracking.ball[-1, 1], [-10, 10])) for s in situations
    }
    lane[situation_key(situations[0])] = None
    return [half, lane]


def fitted(situations: list[Situation], **kwargs: bool) -> OutcomeAwareDistance:
    distance = OutcomeAwareFitter(teams(situations), ball_labels(situations))(situations)
    return replace(distance, **kwargs)


# --- the outcome model -------------------------------------------------------------------------


def test_model_inputs_are_the_mirror_even_columns_then_every_square() -> None:
    states = np.arange(1.0, 2 * len(STATE_NAMES) + 1).reshape(2, len(STATE_NAMES))

    inputs = model_inputs(states)

    even = len(MIRROR_EVEN_COLUMNS)
    assert inputs.shape == (2, even + len(STATE_NAMES))
    np.testing.assert_array_equal(inputs[:, :even], states[:, MIRROR_EVEN_COLUMNS])
    np.testing.assert_array_equal(inputs[:, even:], states**2)


def test_a_mirrored_state_has_the_same_model_inputs() -> None:
    states = np.random.default_rng(0).normal(size=(5, len(STATE_NAMES)))
    mirrored = states.copy()
    mirrored[:, MIRROR_COLUMNS] *= -1

    inputs, mirrored_inputs = model_inputs(states), model_inputs(mirrored)

    np.testing.assert_array_equal(inputs, mirrored_inputs)


def test_the_model_learns_an_outcome_from_the_state() -> None:
    states = np.random.default_rng(1).normal(size=(300, len(STATE_NAMES)))
    ahead_of_halfway = [int(x > 0) for x in states[:, BALL_X]]
    model = OutcomeModel.fit(states, [ahead_of_halfway])
    behind, ahead = np.zeros((2, len(STATE_NAMES)))
    behind[BALL_X], ahead[BALL_X] = -2.0, 2.0

    roots = model.root_probabilities(np.array([behind, ahead]))

    assert roots.shape == (2, 2)
    assert roots[0, 0] > roots[0, 1]
    assert roots[1, 1] > roots[1, 0]


def test_root_probabilities_are_the_square_roots_of_one_distribution_per_outcome() -> None:
    states = np.random.default_rng(2).normal(size=(120, len(STATE_NAMES)))
    two_way = [i % 2 for i in range(120)]
    three_way = [i % 3 for i in range(120)]
    model = OutcomeModel.fit(states, [two_way, three_way])

    roots = model.root_probabilities(states[:7])

    assert model.classes == 5
    np.testing.assert_allclose((roots[:, :2] ** 2).sum(axis=1), 1.0)
    np.testing.assert_allclose((roots[:, 2:] ** 2).sum(axis=1), 1.0)


def test_undefined_labels_are_left_out_and_a_one_class_outcome_gets_no_classifier() -> None:
    states = np.random.default_rng(3).normal(size=(60, len(STATE_NAMES)))
    partly_defined: list[int | None] = [None if i % 5 == 0 else i % 2 for i in range(60)]
    one_class = [1] * 60
    never_defined = [None] * 60

    model = OutcomeModel.fit(states, [partly_defined, one_class, never_defined])

    assert len(model.classifiers) == 1
    assert model.classes == 2


def test_a_model_with_no_classifier_has_no_root_probabilities() -> None:
    states = np.random.default_rng(4).normal(size=(10, len(STATE_NAMES)))
    model = OutcomeModel.fit(states, [[0] * 10])

    roots = model.root_probabilities(states)

    assert roots.shape == (10, 0)


def test_fit_needs_states_and_one_label_per_state() -> None:
    states = np.zeros((4, len(STATE_NAMES)))

    with pytest.raises(ValueError, match="at least one state"):
        OutcomeModel.fit(states[:0], [[]])
    with pytest.raises(ValueError, match="expected 4 labels"):
        OutcomeModel.fit(states, [[0, 1, 0]])


# --- the distance ------------------------------------------------------------------------------


def test_satisfies_the_distance_protocols() -> None:
    fn: DistanceFunction = fitted(corpus())

    assert isinstance(fn, BatchDistanceFunction)
    assert isinstance(fn, GroupedCostDistance)


def test_distance_adds_the_outcome_term_to_the_end_state_distance() -> None:
    situations = corpus()
    a, b = situations[1], situations[2]
    fn = fitted(situations, mirror_invariant=False)

    value = fn(a, b)

    states = np.array([state_features(s.tracking, "Home") for s in (a, b)])
    roots = fn.model.root_probabilities(states)
    state_term = ((states[0] - states[1]) ** 2).sum()
    outcome_term = OUTCOME_WEIGHT * ((roots[0] - roots[1]) ** 2).sum()
    assert outcome_term > 0
    assert value == pytest.approx(np.sqrt(state_term + outcome_term))


def test_the_state_is_the_normalised_end_state() -> None:
    a = situation(5)

    state = state_features(a.tracking, "Home")

    np.testing.assert_array_equal(state, EndStateDistance(teams([a])).state(a))


def test_with_no_classifier_it_equals_the_end_state_distance() -> None:
    situations = corpus(12)
    one_class = [dict.fromkeys(teams(situations), 0)]
    fn = OutcomeAwareFitter(teams(situations), one_class)(situations)
    end_state = EndStateDistance(teams(situations))

    values = fn.distances_to(situations[0], situations)

    np.testing.assert_array_equal(values, end_state.distances_to(situations[0], situations))


def test_it_is_never_smaller_than_the_end_state_distance() -> None:
    situations = corpus()
    fn = fitted(situations)
    end_state = EndStateDistance(teams(situations))

    values = fn.distances_to(situations[3], situations)

    assert (values >= end_state.distances_to(situations[3], situations)).all()


def test_identical_situations_have_zero_distance() -> None:
    situations = corpus()
    twin = replace(situations[4], id="twin")
    fn = OutcomeAwareFitter(teams([*situations, twin]), ball_labels(situations))(situations)

    value = fn(situations[4], twin)

    assert value == 0.0


def test_a_mirrored_copy_is_at_distance_zero_only_when_invariant() -> None:
    situations = corpus()
    copy = replace(mirrored_situation(situations[6]), id="mirrored")
    fitter = OutcomeAwareFitter(teams([*situations, copy]), ball_labels(situations))
    invariant = fitter(situations)
    plain = replace(invariant, mirror_invariant=False)

    mirrored_distance, plain_distance = invariant(situations[6], copy), plain(situations[6], copy)

    assert mirrored_distance == pytest.approx(0.0, abs=1e-9)
    assert plain_distance > 0.1


def test_distance_is_symmetric() -> None:
    situations = corpus()
    fn = fitted(situations)

    there, back = fn(situations[7], situations[8]), fn(situations[8], situations[7])

    assert there == pytest.approx(back)


def test_batched_distances_equal_per_pair_distances_exactly() -> None:
    situations = corpus()
    fn = fitted(situations)

    batched = fn.distances_to(situations[9], situations)

    assert batched.tolist() == [fn(situations[9], candidate) for candidate in situations]
    assert fn.distances_to(situations[9], []).shape == (0,)


def test_it_is_one_frame_of_the_grouped_cost_kernel() -> None:
    situations = corpus()
    a, b = situations[10], situations[11]
    fn = fitted(situations, mirror_invariant=False)

    frame_a, frame_b = fn.frame_features(a), fn.frame_features(b)
    kernel = grouped_cost_dtw(frame_a, frame_b[..., None], fn.cost_terms(fn.width), fn.window)

    assert fn.window == 0
    assert frame_a.shape == (1, fn.width)
    assert fn.width == len(STATE_NAMES) + fn.model.classes
    assert kernel[0] == fn(a, b)


def test_mirror_columns_follow_the_setting() -> None:
    situations = corpus(12)

    invariant, plain = fitted(situations), fitted(situations, mirror_invariant=False)

    assert invariant.mirror_columns == MIRROR_COLUMNS
    assert plain.mirror_columns == ()


def test_cost_terms_reject_another_width() -> None:
    fn = fitted(corpus(12))

    with pytest.raises(ValueError, match="feature columns"):
        fn.cost_terms(fn.width + 1)


def test_a_situation_without_a_possessing_team_is_rejected() -> None:
    situations = corpus(12)
    fn = fitted(situations)
    stranger = replace(situations[0], id="stranger")

    with pytest.raises(KeyError, match="no possessing team"):
        fn(stranger, situations[1])


# --- fitting -----------------------------------------------------------------------------------


def test_precomputed_states_give_the_same_distances() -> None:
    situations = corpus()
    on_the_fly = OutcomeAwareFitter(teams(situations), ball_labels(situations))
    states = precompute_states(situations, teams(situations))
    precomputed = OutcomeAwareFitter(teams(situations), ball_labels(situations), states)

    values = precomputed(situations).distances_to(situations[0], situations)

    np.testing.assert_allclose(
        values, on_the_fly(situations).distances_to(situations[0], situations), rtol=1e-12
    )


def test_the_fit_reads_only_the_training_outcomes() -> None:
    situations = corpus()
    training, held_out = situations[:30], situations[30:]
    labels = ball_labels(situations)
    flipped = [dict(labels[0]), dict(labels[1])]
    for s in held_out:
        flipped[0][situation_key(s)] = 1 - int(labels[0][situation_key(s)] or 0)
        flipped[1][situation_key(s)] = None

    original = OutcomeAwareFitter(teams(situations), labels)(training)
    changed = OutcomeAwareFitter(teams(situations), flipped)(training)

    np.testing.assert_array_equal(
        original.distances_to(held_out[0], training), changed.distances_to(held_out[0], training)
    )


def test_folds_ranked_in_parallel_equal_folds_ranked_in_turn() -> None:
    situations = [situation(seed, match=f"m{seed % 3}") for seed in range(30)]
    states = precompute_states(situations, teams(situations))
    fitter = OutcomeAwareFitter(teams(situations), ball_labels(situations), states)

    parallel = per_fold_rankings(situations, fitter, BruteForceRetriever(), 5, workers=2)

    assert parallel == per_fold_rankings(situations, fitter, BruteForceRetriever(), 5)
