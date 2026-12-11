import numpy as np
import pytest

from distance_similarity_functions import (
    EndStateDTWDistance,
    EndStateHybridDistance,
    HybridWeighting,
)
from nearest_neighbor_retrieval_algorithms import FeatureIndex, HybridFeatureIndex

from .test_feature_index import brute, carrier_corpus, team_corpus


def hybrid(
    end_state_weight: float, invariant: bool = True, window: int = 10
) -> EndStateHybridDistance:
    corpus = team_corpus(40) + carrier_corpus(40)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    dtw = EndStateDTWDistance(teams, window=window, mirror_invariant=invariant)
    return EndStateHybridDistance(dtw, HybridWeighting(end_state_weight, 0.7, 1.3))


@pytest.mark.parametrize("end_state_weight", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("invariant", [True, False])
@pytest.mark.parametrize("threads", [1, 2])
def test_search_equals_brute_force(end_state_weight: float, invariant: bool, threads: int) -> None:
    corpus = team_corpus(40) + carrier_corpus(40)
    distance = hybrid(end_state_weight, invariant)

    index = HybridFeatureIndex.build_hybrid(distance, corpus, threads=threads)

    for query in corpus[::9]:
        expected = brute(query, corpus, distance, 7, query.match_id)
        assert index.search(query, 7, query.match_id) == expected
        assert index.exhaustive_search(query, 7, query.match_id) == expected


def test_it_stores_the_dtws_features_and_prunes() -> None:
    corpus = team_corpus(40) + carrier_corpus(40)
    distance = hybrid(0.5)

    index = HybridFeatureIndex.build_hybrid(distance, corpus, size=len(corpus))
    _, stats = index.search_with_stats(corpus[0], 5, corpus[0].match_id)

    np.testing.assert_array_equal(index.features, FeatureIndex.build(distance.dtw, corpus).features)
    assert stats.scored < stats.candidates


def test_it_has_no_prefix() -> None:
    corpus = team_corpus(8)
    index = HybridFeatureIndex.build_hybrid(hybrid(0.5), corpus)

    with pytest.raises(NotImplementedError, match="no prefix"):
        index.prefix(15)
