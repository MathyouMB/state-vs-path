import numpy as np
import pytest

from distance_similarity_functions.end_state import MIN_FRAMES, EndStateDistance
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from nearest_neighbor_retrieval_algorithms.feature_index import IndexHit
from nearest_neighbor_retrieval_algorithms.state_index import StateIndex

from .test_feature_index import carrier_corpus, cut, team_corpus


@pytest.mark.parametrize("frames", [MIN_FRAMES, 14, 20])
@pytest.mark.parametrize("invariant", [True, False])
def test_a_prefix_equals_brute_force_on_cut_situations(frames: int, invariant: bool) -> None:
    corpus = team_corpus(30) + carrier_corpus(30)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance = EndStateDistance(teams, mirror_invariant=invariant)
    short = [cut(s, frames) for s in corpus]

    index = StateIndex.build(distance, corpus).prefix(frames)

    for query in short[::10]:
        others = [s for s in short if s.match_id != query.match_id]
        found = BruteForceRetriever().search(query, others, distance, 10)
        expected = [IndexHit((r.situation.match_id, r.situation.id), r.distance) for r in found]

        assert index.search(query, 10, query.match_id) == expected


def test_a_prefix_shares_the_stored_states_and_is_made_once() -> None:
    corpus = team_corpus(12)
    index = StateIndex.build(EndStateDistance({(s.match_id, s.id): "Home" for s in corpus}), corpus)

    fifteen = index.prefix(15)
    fifteen_again = index.prefix(15)

    assert fifteen_again is fifteen
    assert np.shares_memory(fifteen.features, index.trajectories)
    assert fifteen.keys == index.keys and len(fifteen) == len(index) == 12


def test_a_prefix_too_short_to_have_a_state_is_rejected() -> None:
    corpus = team_corpus(6)
    index = StateIndex.build(EndStateDistance({(s.match_id, s.id): "Home" for s in corpus}), corpus)

    with pytest.raises(ValueError, match="no state after"):
        index.prefix(MIN_FRAMES - 1)


@pytest.mark.parametrize("frames", [0, 21, 2.5, True])
def test_a_prefix_length_outside_the_situations_is_rejected(frames: int) -> None:
    corpus = team_corpus(6)
    index = StateIndex.build(EndStateDistance({(s.match_id, s.id): "Home" for s in corpus}), corpus)

    with pytest.raises(ValueError, match="frames must be"):
        index.prefix(frames)


def test_situations_of_different_lengths_are_rejected() -> None:
    corpus = [*team_corpus(4), cut(team_corpus(5)[4], 15)]
    distance = EndStateDistance({(s.match_id, s.id): "Home" for s in corpus})

    with pytest.raises(ValueError, match="same length"):
        StateIndex.build(distance, corpus)


def test_an_empty_corpus_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        StateIndex.build(EndStateDistance({}), [])
