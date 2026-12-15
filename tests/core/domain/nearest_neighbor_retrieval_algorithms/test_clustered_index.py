import numpy as np
import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    DtwDistance,
    distance_from_spec,
    named_distance,
    spec_with,
)
from nearest_neighbor_retrieval_algorithms import ClusteredFeatureIndex, FeatureIndex
from nearest_neighbor_retrieval_algorithms.clustered_index import expand_ranges, similarity_order

from .test_feature_index import ball_corpus, ball_situation, carrier_corpus, cut, team_corpus


@pytest.mark.parametrize(("leaf_size", "fanout"), [(1, 2), (4, 3), (16, 4), (1000, 16)])
@pytest.mark.parametrize("k", [1, 5, 40, 500])
def test_ball_search_equals_the_flat_index_exactly(leaf_size: int, fanout: int, k: int) -> None:
    corpus = ball_corpus(300)
    distance = distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=3))
    flat = FeatureIndex.build(distance, corpus)

    clustered = ClusteredFeatureIndex.build(
        distance, corpus, batch=7, leaf_size=leaf_size, fanout=fanout
    )

    for query in corpus[:10]:
        for match in (query.match_id, None):
            assert clustered.search(query, k, match) == flat.search(query, k, match)


def test_multi_agent_search_equals_the_flat_index_exactly() -> None:
    corpus = team_corpus(120)
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["multi_agent"], band_frames=2),
        {(s.match_id, s.id): "Home" for s in corpus},
    )
    flat = FeatureIndex.build(distance, corpus)

    clustered = ClusteredFeatureIndex.build(distance, corpus, leaf_size=4, fanout=3)

    for query in corpus[:8]:
        expected = flat.search(query, 10, query.match_id)
        assert clustered.search(query, 10, query.match_id) == expected


@pytest.mark.parametrize("threads", [1, 2])
def test_interaction_search_equals_the_flat_index_exactly(threads: int) -> None:
    corpus = carrier_corpus(120)
    distance = distance_from_spec(
        spec_with(NAMED_SPECS["interaction"], band_frames=2),
        {(s.match_id, s.id): "Home" for s in corpus},
    )
    flat = FeatureIndex.build(distance, corpus)

    clustered = ClusteredFeatureIndex.build(distance, corpus, threads=threads, leaf_size=4)

    assert clustered.flags is not None and clustered.variable_weights
    for query in corpus[:8]:
        expected = flat.search(query, 10, query.match_id)
        assert clustered.search(query, 10, query.match_id) == expected


@pytest.mark.parametrize("method", ["ball", "interaction"])
@pytest.mark.parametrize("frames", [1, 7, 19])
def test_a_prefix_equals_the_flat_prefix_exactly(method: str, frames: int) -> None:
    corpus = (ball_corpus if method == "ball" else carrier_corpus)(80)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance: DtwDistance = (
        distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=2))
        if method == "ball"
        else distance_from_spec(spec_with(NAMED_SPECS["interaction"], band_frames=2), teams)
    )
    flat = FeatureIndex.build(distance, corpus).prefix(frames)

    clustered = ClusteredFeatureIndex.build(distance, corpus, leaf_size=4, fanout=2).prefix(frames)

    assert all(tier.lower.shape[1] == frames for tier in clustered.tiers)
    for query in [cut(s, frames) for s in corpus[:6]]:
        expected = flat.search(query, 10, query.match_id)
        assert clustered.search(query, 10, query.match_id) == expected


def test_tight_clusters_let_the_search_skip_most_situations() -> None:
    rng = np.random.default_rng(0)
    centres = [np.cumsum(rng.normal(0, 3.0, (20, 2)), axis=0) for _ in range(40)]
    corpus = [
        ball_situation(f"s{i:04d}", centres[i % 40] + rng.normal(0, 0.01, (20, 2)), f"m{i % 7}")
        for i in range(2000)
    ]
    distance = distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=3))
    index = ClusteredFeatureIndex.build(distance, corpus, leaf_size=16)

    hits, stats = index.search_with_stats(corpus[0], 5, corpus[0].match_id)

    assert hits == FeatureIndex.build(distance, corpus).search(corpus[0], 5, corpus[0].match_id)
    assert stats.bounded is not None and stats.bounded < stats.candidates / 10


def test_excluding_everything_returns_nothing() -> None:
    corpus = [s for s in ball_corpus(20) if s.match_id == "m0"]
    index = ClusteredFeatureIndex.build(named_distance("ball"), corpus, leaf_size=2)

    hits, stats = index.search_with_stats(corpus[0], 3, exclude_match="m0")

    assert hits == [] and stats.candidates == 0


def test_the_similarity_order_is_a_permutation_that_groups_similar_rows() -> None:
    summary = np.random.default_rng(1).normal(size=(1000, 5)).astype(np.float32)

    order = similarity_order(summary, leaf_size=8, fanout=4)

    assert sorted(order) == list(range(1000))
    leaves = summary[order][:992].reshape(-1, 8, 5)
    leaf_spread = np.ptp(leaves, axis=1).mean(axis=1)
    assert np.median(leaf_spread) < np.ptp(summary, axis=0).mean() / 2


def test_expand_ranges() -> None:
    assert list(expand_ranges(np.array([[2, 5], [9, 9], [0, 2]]))) == [2, 3, 4, 0, 1]
    assert len(expand_ranges(np.empty((0, 2), dtype=np.int64))) == 0


def test_bad_tree_shapes_are_rejected() -> None:
    corpus = ball_corpus(10)

    with pytest.raises(ValueError, match="leaf_size"):
        ClusteredFeatureIndex.build(named_distance("ball"), corpus, leaf_size=0)
    with pytest.raises(ValueError, match="fanout"):
        ClusteredFeatureIndex.build(named_distance("ball"), corpus, fanout=1)
