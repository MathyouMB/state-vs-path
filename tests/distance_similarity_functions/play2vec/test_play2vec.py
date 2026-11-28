from dataclasses import replace

import numpy as np
import pytest

from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.mirror import mirrored_situation
from distance_similarity_functions.play2vec.model import (
    Play2VecConfig,
    Play2VecDistance,
    Play2VecFitter,
    Play2VecModel,
    fit_play2vec_distance,
    precompute_features,
)
from distance_similarity_functions.play2vec.sequence import (
    GRUParams,
    SequenceAutoencoder,
    train_autoencoder,
)
from distance_similarity_functions.play2vec.skipgram import context_pairs, train_skipgram
from distance_similarity_functions.play2vec.tokens import (
    FEATURE_SIZE,
    MissingSegmentObservationError,
    SegmentTokenizer,
    kmeans,
    segment_features,
)
from evaluation.protocol import per_fold_rankings
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

N = 40  # frames per synthetic situation
SMALL = Play2VecConfig(
    segment_frames=5,
    vocabulary_size=8,
    embedding_dim=8,
    hidden=8,
    epochs=15,
    batch_size=8,
    skipgram_epochs=3,
)


def tracking(rng: np.random.Generator, forward: bool) -> TrackingSequence:
    """Home in possession. forward: a counter-attack deep into the opponent half (+x);
    otherwise slow build-up near the home team's own goal, moving back."""

    if forward:
        ball = np.column_stack([np.linspace(5, 40, N), np.linspace(-10, 10, N)])
    else:
        ball = np.column_stack([np.linspace(-20, -35, N), np.linspace(15, 5, N)])
    ball = ball + rng.normal(scale=0.5, size=ball.shape)
    centre = ball.mean(axis=0)
    home = centre + rng.normal(scale=8.0, size=(1, 11, 2)) + np.zeros((N, 11, 2))
    away = centre + rng.normal(scale=6.0, size=(1, 11, 2)) + np.zeros((N, 11, 2))
    home += np.linspace(0, 1, N)[:, None, None] * ((ball[-1] - ball[0]) / 2)
    return TrackingSequence(np.linspace(0.0, (N - 1) * 0.04, N), ball, home, away)


def corpus(n_per_kind: int = 12) -> tuple[list[Situation], dict[tuple[str, str], str]]:
    rng = np.random.default_rng(1)
    situations = []
    for i in range(2 * n_per_kind):
        forward = i % 2 == 0
        match = "A" if i < n_per_kind else "B"
        sid = f"{'fwd' if forward else 'back'}{i}"
        situations.append(Situation(sid, match, 1, tracking(rng, forward)))
    return situations, {(s.match_id, s.id): "Home" for s in situations}


# --- tokens ---------------------------------------------------------------------------------


def test_segment_features_shape_and_player_order_invariance() -> None:
    situations, _ = corpus(1)
    s = situations[0]
    perm = np.random.default_rng(0).permutation(11)
    seq = s.tracking
    shuffled = Situation(
        s.id,
        s.match_id,
        s.period,
        TrackingSequence(seq.timestamps, seq.ball, seq.home_players[:, perm], seq.away_players),
    )

    f = segment_features(s, "Home", 5)
    shuffled_f = segment_features(shuffled, "Home", 5)

    assert f.shape == (N // 5, FEATURE_SIZE)
    np.testing.assert_allclose(shuffled_f, f)


def test_segment_features_depend_on_which_team_has_the_ball() -> None:
    situations, _ = corpus(1)

    home = segment_features(situations[0], "Home", 5)
    away = segment_features(situations[0], "Away", 5)

    assert not np.allclose(home, away)


def test_occupancy_is_a_distribution_over_cells_and_ignores_missing_players() -> None:
    situations, _ = corpus(1)
    seq = situations[0].tracking
    home = seq.home_players.copy()
    home[:, 3] = np.nan  # a player off the pitch throughout
    s = Situation("x", "A", 1, TrackingSequence(seq.timestamps, seq.ball, home, seq.away_players))

    f = segment_features(s, "Home", 5)

    cells = f.shape[1] - 8
    att, dfn = f[:, 4 : 4 + cells // 2], f[:, 4 + cells // 2 : 4 + cells]
    np.testing.assert_allclose(att.sum(axis=1), 1.0)
    np.testing.assert_allclose(dfn.sum(axis=1), 1.0)


def test_missing_ball_in_a_segment_is_an_error() -> None:
    situations, _ = corpus(1)
    seq = situations[0].tracking
    ball = seq.ball.copy()
    ball[7] = np.nan
    s = Situation(
        "x", "A", 1, TrackingSequence(seq.timestamps, ball, seq.home_players, seq.away_players)
    )

    with pytest.raises(MissingSegmentObservationError, match="segment 1"):
        segment_features(s, "Home", 5)


def test_bad_arguments_are_rejected() -> None:
    situations, _ = corpus(1)

    with pytest.raises(ValueError, match="segment_frames"):
        segment_features(situations[0], "Home", 1)

    with pytest.raises(ValueError, match="possessing team"):
        segment_features(situations[0], "home", 5)

    with pytest.raises(ValueError, match="fewer than one segment"):
        segment_features(situations[0], "Home", N + 1)


def test_kmeans_recovers_separated_clusters() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.1, (50, 2)), rng.normal(10, 0.1, (50, 2))])

    centres = kmeans(x, 2, np.random.default_rng(3))

    np.testing.assert_allclose(sorted(centres[:, 0]), [0, 10], atol=0.1)


def test_kmeans_caps_k_at_the_distinct_points() -> None:
    rng = np.random.default_rng(0)

    centres = kmeans(np.ones((5, 2)), 4, rng)

    assert len(centres) == 1


def test_tokenizer_assigns_each_segment_its_nearest_centre() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.1, (30, 3)), rng.normal(5, 0.1, (30, 3))])

    tok = SegmentTokenizer.fit(x, 2, rng)
    tokens = tok.tokens(x)

    assert tok.vocabulary_size == 2
    assert len(set(tokens[:30])) == 1 and len(set(tokens[30:])) == 1
    assert tokens[0] != tokens[-1]


# --- skip-gram ------------------------------------------------------------------------------


def test_context_pairs_are_symmetric_and_respect_the_window() -> None:
    pairs = {tuple(p) for p in context_pairs([np.array([0, 1, 2])], window=1)}
    lone_token = context_pairs([np.array([5])], window=2)

    assert pairs == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert len(lone_token) == 0


def test_skipgram_puts_tokens_with_shared_contexts_close_together() -> None:
    # Tokens 1 and 2 are interchangeable (both always sit between 0 and 3); 4 sits
    # between 5 and 6 only.
    rng = np.random.default_rng(0)
    sentences = [np.array([0, 1, 3]), np.array([0, 2, 3]), np.array([5, 4, 6])] * 100

    e = train_skipgram(sentences, 7, 8, rng, window=1, epochs=20, learning_rate=0.1)

    def cos(a: int, b: int) -> float:
        return float(e[a] @ e[b] / np.linalg.norm(e[a]) / np.linalg.norm(e[b]))

    assert cos(1, 2) > cos(1, 4) + 0.3


# --- sequence autoencoder -------------------------------------------------------------------


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    model = SequenceAutoencoder.init(embedding_dim=3, hidden=4, vocabulary_size=5, rng=rng)
    targets = rng.integers(0, 5, size=(2, 4))
    embeddings = rng.normal(size=(5, 3))
    clean = embeddings[targets]
    noisy = clean * (rng.random(targets.shape) > 0.3)[..., None]
    eps = 1e-6

    _, grads = model.loss_and_gradients(noisy, clean, targets)

    for array, grad in zip(model.arrays(), grads, strict=True):
        flat, g = array.reshape(-1), grad.reshape(-1)
        for i in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            up, _ = model.loss_and_gradients(noisy, clean, targets)
            flat[i] = old - eps
            down, _ = model.loss_and_gradients(noisy, clean, targets)
            flat[i] = old

            assert (up - down) / (2 * eps) == pytest.approx(g[i], rel=1e-4, abs=1e-8)


def test_gru_params_have_the_expected_shapes() -> None:
    p = GRUParams.init(3, 4, np.random.default_rng(0))

    assert [a.shape for a in p.arrays()] == [(3, 12), (4, 12), (12,), (12,)]


def test_training_reduces_reconstruction_loss_and_handles_mixed_lengths() -> None:
    rng = np.random.default_rng(0)
    sequences = [rng.integers(0, 6, size=4 + (i % 2)) for i in range(40)]
    embeddings = rng.normal(size=(6, 4))

    model, history = train_autoencoder(
        sequences, embeddings, hidden=12, rng=rng, epochs=40, batch_size=8, learning_rate=0.02
    )
    encoded = model.encode(embeddings[sequences[0]][None])

    assert history[-1] < 0.7 * history[0]
    assert encoded.shape == (1, 12)


def test_mask_probability_must_be_below_one() -> None:
    with pytest.raises(ValueError, match="mask_probability"):
        train_autoencoder(
            [np.array([0, 1])], np.eye(2), 2, np.random.default_rng(0), mask_probability=1.0
        )


# --- the distance ---------------------------------------------------------------------------


def test_distance_is_a_metric_on_play_vectors_and_satisfies_the_protocol() -> None:
    situations, teams = corpus()
    a, b, c = situations[:3]

    distance: DistanceFunction = fit_play2vec_distance(situations, teams, SMALL)

    assert distance(a, a) == 0.0
    assert distance(a, b) == pytest.approx(distance(b, a))
    assert distance(a, c) <= distance(a, b) + distance(b, c) + 1e-12
    assert distance(a, b) > 0


def test_fitting_is_deterministic_for_a_seed() -> None:
    situations, teams = corpus()

    m1 = Play2VecModel.fit(situations, teams, SMALL)
    m2 = Play2VecModel.fit(situations, teams, SMALL)

    np.testing.assert_array_equal(m1.embed(situations[0], "Home"), m2.embed(situations[0], "Home"))
    assert m1.training_loss[-1] < m1.training_loss[0]


def test_identical_situations_in_other_matches_are_at_distance_zero() -> None:
    situations, teams = corpus()
    s = situations[0]
    copy = Situation("copy", "Z", 2, s.tracking)
    distance = fit_play2vec_distance(situations, {**teams, ("Z", "copy"): "Home"}, SMALL)

    result = distance(s, copy)

    assert result == 0.0


def test_nearest_neighbours_share_the_kind_of_play() -> None:
    situations, teams = corpus()
    distance = fit_play2vec_distance(situations, teams, SMALL)

    agree = 0
    for q in situations:
        others = [s for s in situations if s is not q]
        nearest = min(others, key=lambda s: distance(q, s))
        agree += nearest.id.startswith("fwd") == q.id.startswith("fwd")

    assert agree >= 0.9 * len(situations)


def test_vectors_are_cached_per_situation() -> None:
    situations, teams = corpus()
    distance = fit_play2vec_distance(situations, teams, SMALL)
    assert isinstance(distance, Play2VecDistance)

    first = distance.vector(situations[0])
    second = distance.vector(situations[0])

    assert second is first


def with_mirror_copy(
    situations: list[Situation], teams: dict[tuple[str, str], str]
) -> tuple[Situation, Situation]:
    original = situations[0]
    copy = replace(mirrored_situation(original), id="mirror", match_id="B")
    teams[(copy.match_id, copy.id)] = "Home"
    return original, copy


@pytest.mark.parametrize("invariant", [True, False])
def test_a_mirrored_copy_is_at_distance_zero_only_when_mirror_invariant(invariant: bool) -> None:
    situations, teams = corpus()
    original, copy = with_mirror_copy(situations, teams)
    model = fit_play2vec_distance(situations, teams, SMALL).model
    distance = Play2VecDistance(model, teams, mirror_invariant=invariant)

    value = distance(original, copy)

    assert (value == 0.0) is invariant


def test_the_mirror_invariant_distance_is_symmetric_and_the_smallest_of_four() -> None:
    situations, teams = corpus()
    model = fit_play2vec_distance(situations, teams, SMALL).model
    distance = Play2VecDistance(model, teams)
    a, b = situations[0], situations[1]
    a_vectors, b_vectors = distance.vectors(a), distance.vectors(b)
    smallest = min(float(np.linalg.norm(u - v)) for u in a_vectors for v in b_vectors)

    forward, backward = distance(a, b), distance(b, a)

    assert len(a_vectors) == 2
    assert forward == pytest.approx(smallest, rel=1e-12)
    assert backward == pytest.approx(forward, rel=1e-12)


def test_precomputed_mirrored_features_give_the_same_distances() -> None:
    situations, teams = corpus()
    model = fit_play2vec_distance(situations, teams, SMALL).model
    mirrored = precompute_features(situations, teams, SMALL, mirrored=True)
    computed = Play2VecDistance(model, teams)
    precomputed = Play2VecDistance(model, teams, mirrored_features=mirrored)
    q, rest = situations[0], situations[1:]

    expected = computed.distances_to(q, rest)
    values = precomputed.distances_to(q, rest)

    np.testing.assert_array_equal(values, expected)


def test_unknown_possessing_team_is_a_key_error() -> None:
    situations, teams = corpus()
    distance = fit_play2vec_distance(situations, teams, SMALL)
    stranger = Situation("new", "Q", 1, situations[0].tracking)

    with pytest.raises(KeyError):
        distance(situations[0], stranger)


def test_an_empty_fit_is_rejected() -> None:
    _, teams = corpus()

    with pytest.raises(ValueError, match="no situations"):
        Play2VecModel.fit([], teams, SMALL)


def test_batched_distances_equal_pairwise_distances_exactly() -> None:
    situations, teams = corpus()
    distance = fit_play2vec_distance(situations, teams, SMALL)
    q, rest = situations[0], situations[1:]

    batched = distance.distances_to(q, rest)
    none = distance.distances_to(q, [])

    assert list(batched) == [distance(q, c) for c in rest]
    assert len(none) == 0


def test_precomputed_features_give_the_same_model() -> None:
    situations, teams = corpus()
    features = precompute_features(situations, teams, SMALL)

    plain = Play2VecFitter(teams, SMALL)(situations)
    shared = Play2VecFitter(teams, SMALL, features)(situations)

    for s in situations[:4]:
        np.testing.assert_array_equal(plain.vector(s), shared.vector(s))


def test_parallel_folds_equal_serial_folds() -> None:
    situations, teams = corpus()
    third = [Situation(f"c{i}", "C", 1, s.tracking) for i, s in enumerate(situations[:6])]
    situations += third
    teams.update({(s.match_id, s.id): "Home" for s in third})
    fitter = Play2VecFitter(teams, SMALL, precompute_features(situations, teams, SMALL))

    serial = per_fold_rankings(situations, fitter, BruteForceRetriever(), 5)
    parallel = per_fold_rankings(situations, fitter, BruteForceRetriever(), 5, workers=2)

    assert parallel == serial
    assert all(m != q_m for (q_m, _), ns in serial.items() for m, _ in ns)
