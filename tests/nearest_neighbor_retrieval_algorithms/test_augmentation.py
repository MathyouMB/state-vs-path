import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from nearest_neighbor_retrieval_algorithms.augmentation import (
    AugmentationSettings,
    augment,
    augmented_corpus,
    is_augmented,
    jitter,
    mirror,
    permute_players,
    time_warp,
)
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

N = 25


def players(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (N, 10, 2)), axis=0)
    team = np.concatenate([np.tile([keeper_x, 0.0], (N, 1, 1)), outfield], axis=1)
    return np.concatenate([team, np.full((N, 1, 2), np.nan)], axis=1)  # one unused slot


def tracking(seed: int) -> TrackingSequence:
    rng = np.random.default_rng(seed)
    return TrackingSequence(
        timestamps=np.asarray(np.arange(N) * 0.04, dtype=np.float64),
        ball=np.cumsum(rng.normal(0, 1.0, (N, 2)), axis=0),
        home_players=players(rng, -48.0),
        away_players=players(rng, 48.0),
    )


def situations(count: int) -> list[Situation]:
    return [Situation(f"s{i}", f"m{i % 3}", 1, tracking(i)) for i in range(count)]


def teams_of(corpus: list[Situation]) -> dict[tuple[str, str], str]:
    return {(s.match_id, s.id): "Home" for s in corpus}


def test_mirror_flips_y_and_twice_is_the_identity() -> None:
    t = tracking(0)

    m = mirror(t)
    twice = mirror(m)

    np.testing.assert_array_equal(m.ball[:, 0], t.ball[:, 0])
    np.testing.assert_array_equal(m.ball[:, 1], -t.ball[:, 1])
    np.testing.assert_array_equal(twice.home_players, t.home_players)
    np.testing.assert_array_equal(m.timestamps, t.timestamps)


def test_time_warp_of_zero_strength_is_the_identity() -> None:
    t = tracking(1)

    w = time_warp(t, 0.0)

    np.testing.assert_array_equal(w.ball, t.ball)


def test_time_warp_keeps_endpoints_and_observed_slots() -> None:
    t = tracking(1)

    w = time_warp(t, 0.4)

    np.testing.assert_allclose(w.ball[[0, -1]], t.ball[[0, -1]])
    assert not np.array_equal(w.ball, t.ball)
    assert np.isnan(w.home_players[:, -1]).all()  # an unused slot stays unused
    assert not np.isnan(w.home_players[:, :-1]).any()  # observed slots stay observed


def test_time_warp_strength_must_be_below_one() -> None:
    t = tracking(1)

    with pytest.raises(ValueError, match="strength"):
        time_warp(t, 1.0)


def test_a_linear_motion_is_read_at_the_warped_times() -> None:
    line = np.column_stack([np.arange(N, dtype=np.float64), np.zeros(N)])
    t = TrackingSequence(np.zeros(N), line, np.zeros((N, 1, 2)), np.zeros((N, 1, 2)))
    k = np.arange(N)
    expected = k + 0.3 * (N - 1) / np.pi * np.sin(np.pi * k / (N - 1))

    warped = time_warp(t, 0.3)

    np.testing.assert_allclose(warped.ball[:, 0], expected)


def test_permuting_players_changes_no_distance_beyond_rounding() -> None:
    corpus = situations(1)
    original = corpus[0]

    permuted = Situation(
        "p", original.match_id, 1, permute_players(original.tracking, np.random.default_rng(3))
    )
    teams = {**teams_of(corpus), (permuted.match_id, "p"): "Home"}
    distance = MultiAgentDistance(teams)(original, permuted)

    assert not np.array_equal(permuted.tracking.home_players, original.tracking.home_players)
    # Zero up to rounding: the same positions are averaged in a different order.
    assert distance == pytest.approx(0.0, abs=1e-12)


def test_jitter_adds_noise_of_the_given_size_and_keeps_nan() -> None:
    t = tracking(2)

    j = jitter(t, 0.5, np.random.default_rng(0))
    noise = (j.home_players - t.home_players)[:, :-1]

    assert 0.4 < float(np.std(noise)) < 0.6
    assert np.isnan(j.home_players[:, -1]).all()


def test_jitter_of_zero_size_is_the_identity() -> None:
    t = tracking(2)

    j = jitter(t, 0.0, np.random.default_rng(0))

    np.testing.assert_array_equal(j.ball, t.ball)


def test_jitter_size_must_not_be_negative() -> None:
    t = tracking(2)

    with pytest.raises(ValueError, match="sigma"):
        jitter(t, -1.0, np.random.default_rng(0))


def test_augmented_corpus_is_real_situations_then_valid_deterministic_variants() -> None:
    real = situations(6)
    teams = teams_of(real)
    sources = {s.id: s for s in real}

    corpus = list(augmented_corpus(real, teams, 20, seed=5))
    again = list(augmented_corpus(real, teams, 20, seed=5))
    variants = [s for s, _ in corpus[6:]]
    multi = MultiAgentDistance({(s.match_id, s.id): team for s, team in corpus})

    assert len(corpus) == 20
    assert [s for s, _ in corpus[:6]] == real
    assert all(is_augmented(v) for v in variants) and not any(is_augmented(s) for s in real)
    assert len({(s.match_id, s.id) for s, _ in corpus}) == 20
    for variant in variants:
        source = sources[variant.id.split("+aug")[0]]
        assert (variant.match_id, variant.period) == (source.match_id, source.period)
    for variant in variants:  # complete enough for both distances
        assert multi.frame_features(variant).shape == multi.frame_features(real[0]).shape
        assert np.isfinite(BallDTWDistance()(real[0], variant))
    for (a, _), (b, _) in zip(corpus, again, strict=True):
        assert a.id == b.id
        np.testing.assert_array_equal(a.tracking.ball, b.tracking.ball)


def test_a_size_below_the_real_count_is_a_seeded_subset() -> None:
    real = situations(10)

    subset = [s for s, _ in augmented_corpus(real, teams_of(real), 4, seed=1)]
    again = [s for s, _ in augmented_corpus(real, teams_of(real), 4, seed=1)]

    assert len(subset) == 4 and all(s in real for s in subset)
    assert subset == again


def test_bad_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="size"):
        list(augmented_corpus([], {}, 3))

    with pytest.raises(ValueError, match="mirror_probability"):
        AugmentationSettings(mirror_probability=2.0)

    with pytest.raises(ValueError, match="max_time_warp"):
        AugmentationSettings(max_time_warp=1.0)


def test_augment_without_jitter_keeps_the_shape() -> None:
    settings = AugmentationSettings(jitter_sigma_m=0.0)

    t = augment(tracking(0), np.random.default_rng(0), settings)

    assert t.ball.shape == (N, 2)
