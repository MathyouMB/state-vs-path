import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.dtw.banded import CostTerm
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from nearest_neighbor_retrieval_algorithms.clustered_index import ClusteredFeatureIndex
from nearest_neighbor_retrieval_algorithms.feature_index import FeatureIndex
from nearest_neighbor_retrieval_algorithms.prefix_signature_index import (
    SIGNATURE_BLOCK_FRAMES,
    PrefixSignatureIndex,
    prefix_signatures,
)
from soccer_situation_domain.situation import Situation

from .test_feature_index import ball_corpus, ball_situation, carrier_corpus, cut, team_corpus

Distance = BallDTWDistance | MultiAgentDistance | InteractionAwareDistance


def corpus_and_distance(method: str, size: int = 80) -> tuple[list[Situation], Distance]:
    corpus = {"ball": ball_corpus, "multi_agent": team_corpus, "interaction": carrier_corpus}[
        method
    ](size)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance: Distance = (
        BallDTWDistance(window=2)
        if method == "ball"
        else MultiAgentDistance(teams, window=2)
        if method == "multi_agent"
        else InteractionAwareDistance(teams, window=2)
    )
    return corpus, distance


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
@pytest.mark.parametrize("frames", [1, 7, 20])
def test_a_prefix_search_equals_the_flat_index_exactly(method: str, frames: int) -> None:
    corpus, distance = corpus_and_distance(method)
    flat = FeatureIndex.build(distance, corpus).prefix(frames)

    index = PrefixSignatureIndex.build(distance, corpus, leaf_size=4, fanout=2).prefix(frames)

    assert isinstance(index, PrefixSignatureIndex)
    for query in [cut(s, frames) for s in corpus[:6]]:
        assert index.search(query, 10, query.match_id) == flat.search(query, 10, query.match_id)


def test_a_signature_is_each_block_s_mean_weighted_by_the_lengths_that_include_it() -> None:
    frames = 2 * SIGNATURE_BLOCK_FRAMES + 5  # two whole blocks and a part of one
    features = np.zeros((frames, 3, 2))
    features[:, 0, 0] = np.arange(frames)  # situation 0's first column counts frames
    features[:, 2, 1] = 1.0  # situation 1's last column, which no term reads
    terms = [CostTerm((0, 1), 2.0)]  # rms over two columns: scaled by 2 / sqrt(2)

    signatures = prefix_signatures(features, terms)

    starts = np.arange(0, frames, SIGNATURE_BLOCK_FRAMES)
    means = [np.arange(frames)[start : start + SIGNATURE_BLOCK_FRAMES].mean() for start in starts]
    shares = (frames - starts) / frames
    assert signatures.shape == (2, 3 * 2) and signatures.dtype == np.float32
    np.testing.assert_allclose(signatures[0, ::2], np.array(means) * np.sqrt(2) * np.sqrt(shares))
    assert not signatures[0, 1::2].any() and not signatures[1].any()


def starts_then_a_late_jump(count: int) -> list[Situation]:
    """Balls that stay where they start, at x = 0 or 40 m, then jump at random in their last
    0.4 s block (variance about 800 m^2, against 400 between the starts): the last block is
    the most spread out, but by less than four times the first, four being the last
    block's share of query lengths, 1/4, upside down."""
    rng = np.random.default_rng(3)
    frames = 4 * SIGNATURE_BLOCK_FRAMES
    corpus = []
    for i in range(count):
        ball: NDArray[np.float64] = np.zeros((frames, 2))
        ball[:, 0] = 40.0 * (i % 2)
        ball[3 * SIGNATURE_BLOCK_FRAMES :, 0] += rng.normal(0, np.sqrt(800.0))
        corpus.append(ball_situation(f"s{i:03d}", ball, f"m{i % 5}"))
    return corpus


def test_situations_that_start_alike_share_the_smallest_boxes() -> None:
    corpus = starts_then_a_late_jump(64)
    distance = BallDTWDistance(window=2)
    starts = {s.id: s.tracking.ball[0, 0] for s in corpus}

    by_signature = PrefixSignatureIndex.build(distance, corpus, leaf_size=8, fanout=2)
    by_whole = ClusteredFeatureIndex.build(distance, corpus, leaf_size=8, fanout=2)

    def mixed_leaves(index: ClusteredFeatureIndex) -> int:
        leaves = [index.keys[begin : begin + 8] for begin in range(0, len(index), 8)]
        return sum(len({starts[key[1]] for key in leaf}) > 1 for leaf in leaves)

    assert mixed_leaves(by_signature) == 0
    assert mixed_leaves(by_whole) > 0
