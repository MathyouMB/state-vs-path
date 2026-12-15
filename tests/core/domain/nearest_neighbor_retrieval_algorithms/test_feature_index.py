from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions import (
    NAMED_SPECS,
    ComposedDistance,
    DtwDistance,
    distance_from_spec,
    mirrored_situation,
    named_distance,
    spec_with,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, FeatureIndex, IndexHit
from nearest_neighbor_retrieval_algorithms.feature_index import ScoredSituations
from soccer_situation_domain import Situation, TrackingSequence

Distance = ComposedDistance


def ball_situation(sid: str, ball: NDArray[np.float64], match: str) -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )
    return Situation(id=sid, match_id=match, period=1, tracking=tracking)


def ball_corpus(size: int, seed: int = 0, n: int = 20) -> list[Situation]:
    """Random-walk balls over 5 matches; every fifth duplicates another (tied distances)."""
    rng = np.random.default_rng(seed)
    balls = [np.cumsum(rng.normal(0, 1.0, (n, 2)), axis=0) for _ in range(size)]
    for i in range(0, size, 5):
        balls[i] = balls[(i * 7 + 3) % size].copy()
    return [ball_situation(f"s{i:03d}", b, f"m{i % 5}") for i, b in enumerate(balls)]


def players(rng: np.random.Generator, keeper_x: float, n: int) -> NDArray[np.float64]:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (n, 10, 2)), axis=0)
    return np.concatenate([np.tile([keeper_x, 0.0], (n, 1, 1)), outfield], axis=1)


def team_corpus(size: int, n: int = 20) -> list[Situation]:
    out = []
    for i in range(size):
        rng = np.random.default_rng(i)
        tracking = TrackingSequence(
            timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
            ball=np.cumsum(rng.normal(0, 1.0, (n, 2)), axis=0),
            home_players=players(rng, -48.0, n),
            away_players=players(rng, 48.0, n),
        )
        out.append(Situation(id=f"t{i:03d}", match_id=f"m{i % 4}", period=1, tracking=tracking))
    return out


def brute(
    query: Situation, corpus: list[Situation], distance: Distance, k: int, match: str | None
) -> list[IndexHit]:
    others = [s for s in corpus if s.match_id != match]
    found = BruteForceRetriever().search(query, others, distance, k)
    return [IndexHit((r.situation.match_id, r.situation.id), r.distance) for r in found]


def test_scored_situations_threshold_is_the_kth_smallest_distance() -> None:
    scored = ScoredSituations(k=3)

    thresholds = [scored.threshold()]
    for rows, distances in (([4, 0], [5.0, 1.0]), ([7], [3.0]), ([2], [2.0])):
        scored.add(np.array(rows, dtype=np.int64), np.array(distances))
        thresholds.append(scored.threshold())

    assert thresholds == [np.inf, np.inf, 5.0, 3.0]
    assert len(scored) == 4
    assert scored.rows.tolist() == [4, 0, 7, 2]
    assert scored.distances.tolist() == [5.0, 1.0, 3.0, 2.0]


def test_scored_situations_start_empty() -> None:
    scored = ScoredSituations(k=3)

    rows, distances = scored.rows, scored.distances

    assert len(scored) == len(rows) == len(distances) == 0
    assert rows.dtype == np.int64


@pytest.mark.parametrize("batch", [1, 7, 256])
@pytest.mark.parametrize("k", [1, 5, 40, 500])
def test_ball_index_equals_brute_force_exactly(batch: int, k: int) -> None:
    corpus = ball_corpus(300)
    distance = distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=3))
    index = FeatureIndex.build(distance, corpus, batch=batch)

    for query in corpus[:10]:
        for match in (query.match_id, None):
            hits = index.search(query, k, exclude_match=match)

            assert hits == brute(query, corpus, distance, k, match)


def test_multi_agent_index_equals_brute_force_exactly() -> None:
    corpus = team_corpus(80)
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["multi_agent"], band_frames=2),
        {(s.match_id, s.id): "Home" for s in corpus},
    )
    index = FeatureIndex.build(distance, corpus)

    for query in corpus[:8]:
        hits = index.search(query, 10, query.match_id)

        assert hits == brute(query, corpus, distance, 10, query.match_id)


@pytest.mark.parametrize("invariant", [True, False])
def test_end_state_index_equals_brute_force_exactly(invariant: bool) -> None:
    corpus = team_corpus(80)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["end_state"], mirror_invariant=invariant), teams
    )
    index = FeatureIndex.build(distance, corpus)

    for query in corpus[:8]:
        hits = index.search(query, 10, query.match_id)

        assert hits == brute(query, corpus, distance, 10, query.match_id)


@pytest.mark.parametrize("invariant", [True, False])
def test_a_mirrored_copy_is_found_at_distance_zero_only_when_mirror_invariant(
    invariant: bool,
) -> None:
    corpus = team_corpus(40)
    query = corpus[0]
    copy = replace(mirrored_situation(query), id="mirror", match_id="m1")
    stored = [*corpus, copy]
    teams = {(s.match_id, s.id): "Home" for s in stored}
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["multi_agent"], band_frames=2, mirror_invariant=invariant), teams
    )
    index = FeatureIndex.build(distance, stored)

    hits = index.search(query, 5, exclude_match=query.match_id)

    assert hits == brute(query, stored, distance, 5, query.match_id)
    assert (hits[0] == IndexHit(("m1", "mirror"), 0.0)) is invariant


def test_a_query_outside_the_index_is_searched_against_everything() -> None:
    corpus = ball_corpus(50)
    outsider = ball_situation("new", np.cumsum(np.ones((20, 2)), axis=0), "m9")
    index = FeatureIndex.build(named_distance("ball"), corpus)

    hits, stats = index.search_with_stats(outsider, 3)

    assert stats.candidates == 50
    assert hits == brute(outsider, corpus, named_distance("ball"), 3, None)


def test_the_index_prunes_and_reports_it() -> None:
    corpus = ball_corpus(400)
    index = FeatureIndex.build(named_distance("ball"), corpus, batch=8)

    _, stats = index.search_with_stats(corpus[1], 5, exclude_match=corpus[1].match_id)

    assert stats.candidates == 320  # 400 minus the 80 of the query's match
    assert 5 <= stats.scored < stats.candidates
    assert stats.bound_seconds >= 0 and stats.refine_seconds >= 0


def test_building_from_a_generator_with_a_size_equals_building_from_a_list() -> None:
    corpus = ball_corpus(5000)  # more than one build block

    def stream() -> Iterator[Situation]:
        yield from corpus

    a = FeatureIndex.build(named_distance("ball"), corpus)
    b = FeatureIndex.build(named_distance("ball"), stream(), size=len(corpus))

    np.testing.assert_array_equal(a.features, b.features)
    assert a.keys == b.keys
    assert a.search(corpus[3], 4, "m3") == b.search(corpus[3], 4, "m3")


def test_build_rejects_bad_input() -> None:
    corpus = ball_corpus(10)
    short = ball_situation("short", np.zeros((5, 2)), "m1")

    with pytest.raises(ValueError, match="at least one"):
        FeatureIndex.build(named_distance("ball"), [])

    with pytest.raises(ValueError, match="expected 11"):
        FeatureIndex.build(named_distance("ball"), iter(corpus), size=11)

    with pytest.raises(ValueError, match="more than size"):
        FeatureIndex.build(named_distance("ball"), iter(corpus), size=9)

    with pytest.raises(ValueError, match="duplicate"):
        FeatureIndex.build(named_distance("ball"), [corpus[0], corpus[0]])

    with pytest.raises(ValueError, match="same length"):
        FeatureIndex.build(named_distance("ball"), [corpus[0], short])


def test_search_rejects_bad_input() -> None:
    corpus = ball_corpus(10)
    short = ball_situation("short", np.zeros((5, 2)), "m1")
    index = FeatureIndex.build(named_distance("ball"), corpus)

    with pytest.raises(ValueError, match="query features"):
        index.search(short, 1)

    with pytest.raises(ValueError, match="k must be"):
        index.search(corpus[0], 0)


def test_excluding_everything_returns_nothing() -> None:
    corpus = [s for s in ball_corpus(10) if s.match_id == "m1"]
    index = FeatureIndex.build(named_distance("ball"), corpus)

    hits = index.search(corpus[0], 3, exclude_match="m1")

    assert hits == []
    assert len(index) == len(corpus)


def test_exhaustive_search_equals_search() -> None:
    corpus = ball_corpus(200)
    index = FeatureIndex.build(named_distance("ball"), corpus, batch=16)

    for query in corpus[:5]:
        expected = brute(query, corpus, named_distance("ball"), 7, query.match_id)

        exhaustive = index.exhaustive_search(query, 7, query.match_id)
        pruned = index.search(query, 7, query.match_id)

        assert exhaustive == expected
        assert pruned == expected


def test_exhaustive_search_rejects_a_bad_k() -> None:
    corpus = ball_corpus(200)
    index = FeatureIndex.build(named_distance("ball"), corpus, batch=16)

    with pytest.raises(ValueError, match="k must be"):
        index.exhaustive_search(corpus[0], 0)


def test_threads_give_identical_results() -> None:
    corpus = ball_corpus(400)

    one = FeatureIndex.build(named_distance("ball"), corpus)
    many = FeatureIndex.build(named_distance("ball"), corpus, threads=2)

    assert many.threads == 2
    for query in corpus[:6]:
        assert many.search(query, 9, query.match_id) == one.search(query, 9, query.match_id)


def test_a_bad_thread_count_is_rejected() -> None:
    corpus = ball_corpus(400)

    with pytest.raises(ValueError, match="threads"):
        FeatureIndex.build(named_distance("ball"), corpus, threads=0)


def carrier_corpus(size: int, n: int = 20) -> list[Situation]:
    """Teams with a ball that follows an attacker in some frames and is loose (far from
    everyone) in others, so interaction features are undefined there."""
    out = []
    for i in range(size):
        rng = np.random.default_rng(100 + i)
        home, away = players(rng, -48.0, n), players(rng, 48.0, n)
        ball = home[:, 3] + rng.normal(0, 0.5, (n, 2))
        ball[rng.random(n) < 0.4] = [60.0, 40.0]
        tracking = TrackingSequence(
            timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
            ball=ball,
            home_players=home,
            away_players=away,
        )
        out.append(Situation(id=f"c{i:03d}", match_id=f"m{i % 4}", period=1, tracking=tracking))
    return out


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("weights", [{}, {"carrier_status": 1.0, "offensive_support": 0.0}])
def test_interaction_index_equals_brute_force_exactly(
    threads: int, weights: dict[str, float]
) -> None:
    corpus = carrier_corpus(80)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["interaction"], band_frames=2, weights=weights), teams
    )

    index = FeatureIndex.build(distance, corpus, threads=threads, batch=16)

    assert index.flags is not None and index.variable_weights
    assert np.isnan(index.features).any()  # undefined interaction values are kept
    for query in corpus[:8]:
        others = [s for s in corpus if s.match_id != query.match_id]
        found = BruteForceRetriever().search(query, others, distance, 10)
        expected = [IndexHit((r.situation.match_id, r.situation.id), r.distance) for r in found]

        assert index.search(query, 10, query.match_id) == expected
        assert index.exhaustive_search(query, 10, query.match_id) == expected


def test_flags_must_match_the_distance() -> None:
    corpus = ball_corpus(5)

    index = FeatureIndex.build(named_distance("ball"), corpus)

    assert index.flags is None and not index.variable_weights
    with pytest.raises(ValueError, match="flags"):
        FeatureIndex(
            named_distance("ball"), index.features, index.keys, flags=np.zeros((20, 5), bool)
        )


def test_only_a_variable_weight_distance_has_a_second_bounding_stage() -> None:
    corpus = carrier_corpus(80)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    interaction = FeatureIndex.build(
        distance_from_spec(spec_with(NAMED_SPECS["interaction"], band_frames=2), teams), corpus
    )
    ball = FeatureIndex.build(named_distance("ball"), ball_corpus(80))

    _, interaction_stats = interaction.search_with_stats(corpus[0], 5, corpus[0].match_id)
    _, ball_stats = ball.search_with_stats(ball_corpus(80)[0], 5)

    assert 0 < interaction_stats.second_stage <= interaction_stats.candidates
    assert ball_stats.second_stage == 0


def cut(situation: Situation, frames: int) -> Situation:
    t = situation.tracking
    tracking = TrackingSequence(
        timestamps=t.timestamps[:frames],
        ball=t.ball[:frames],
        home_players=t.home_players[:frames],
        away_players=t.away_players[:frames],
    )
    return Situation(id=situation.id, match_id=situation.match_id, period=1, tracking=tracking)


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
@pytest.mark.parametrize("frames", [1, 2, 7, 19])
def test_a_prefix_index_equals_brute_force_on_cut_situations(method: str, frames: int) -> None:
    # Exact because the features are causal: a situation's first frames have the same
    # features whether or not the rest of it is there.
    corpus = {"ball": ball_corpus, "multi_agent": team_corpus, "interaction": carrier_corpus}[
        method
    ](60)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance: DtwDistance = (
        distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=2))
        if method == "ball"
        else distance_from_spec(spec_with(NAMED_SPECS["multi_agent"], band_frames=2), teams)
        if method == "multi_agent"
        else distance_from_spec(spec_with(NAMED_SPECS["interaction"], band_frames=2), teams)
    )
    short = [cut(s, frames) for s in corpus]

    index = FeatureIndex.build(distance, corpus, batch=8).prefix(frames)

    assert index.frames == frames
    for query in short[:6]:
        others = [s for s in short if s.match_id != query.match_id]
        found = BruteForceRetriever().search(query, others, distance, 10)
        expected = [IndexHit((r.situation.match_id, r.situation.id), r.distance) for r in found]

        assert index.search(query, 10, query.match_id) == expected
        assert index.exhaustive_search(query, 10, query.match_id) == expected


def test_a_prefix_shares_the_stored_features_and_is_made_once() -> None:
    index = FeatureIndex.build(
        distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=2)), ball_corpus(20)
    )

    five = index.prefix(5)
    five_again = index.prefix(5)
    whole = index.prefix(index.frames)

    assert five_again is five
    assert whole is index
    assert np.shares_memory(five.features, index.features)
    assert five.keys == index.keys and len(five) == len(index)


@pytest.mark.parametrize("frames", [0, -3, 21, True])
def test_a_prefix_must_be_a_length_the_index_has(frames: int) -> None:
    index = FeatureIndex.build(
        distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=2)), ball_corpus(10)
    )

    with pytest.raises(ValueError, match="frames must be"):
        index.prefix(frames)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_check_distances_names_the_first_situation_with_a_bad_distance(bad: float) -> None:
    index = FeatureIndex.build(
        distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=2)), ball_corpus(10)
    )
    rows = np.array([7, 2, 4])

    with pytest.raises(ValueError, match="not finite and >= 0") as error:
        index.check_distances(rows, np.array([0.0, bad, bad]))

    assert str(index.keys[2]) in str(error.value)
