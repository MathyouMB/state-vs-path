import math
from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import BallDTWDistance, MissingBallObservationError
from distance_similarity_functions.base import DistanceFunction
from nearest_neighbor_retrieval_algorithms.base import Retriever, SearchResult
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

REAL_GAMES = Path(__file__).resolve().parents[2] / "data/raw/metrica/data"


def sit(sid: str, x: float = 0.0, match: str = "m1") -> Situation:
    """A one-frame situation whose ball x encodes its 'position' for the fake distance."""
    tracking = TrackingSequence(
        timestamps=np.zeros(1),
        ball=np.array([[x, 0.0]]),
        home_players=np.zeros((1, 1, 2)),
        away_players=np.zeros((1, 1, 2)),
    )
    return Situation(id=sid, match_id=match, period=1, tracking=tracking)


def ball_x_gap(a: Situation, b: Situation) -> float:
    return abs(float(a.tracking.ball[0, 0] - b.tracking.ball[0, 0]))


class CountingDistance:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, a: Situation, b: Situation) -> float:
        self.calls.append(b.id)
        return ball_x_gap(a, b)


def ids(results: list[SearchResult]) -> list[str]:
    return [r.situation.id for r in results]


retriever = BruteForceRetriever()


# --- ranking ------------------------------------------------------------------------


def test_returns_k_nearest_in_ascending_distance() -> None:
    corpus = [sit("far", 9), sit("near", 1), sit("mid", 4), sit("next", 2)]

    results = retriever.search(sit("q", 0), corpus, ball_x_gap, k=3)

    assert ids(results) == ["near", "next", "mid"]
    assert [r.distance for r in results] == [1.0, 2.0, 4.0]


def test_scores_every_candidate() -> None:
    corpus = [sit(f"s{i}", i) for i in range(6)]
    distance = CountingDistance()

    retriever.search(sit("q", 0), corpus, distance, k=1)

    assert sorted(distance.calls) == sorted(s.id for s in corpus)


def test_k_larger_than_corpus_returns_everything() -> None:
    results = retriever.search(sit("q", 0), [sit("a", 2), sit("b", 1)], ball_x_gap, k=10)

    assert ids(results) == ["b", "a"]


def test_ties_are_broken_deterministically_by_match_then_id() -> None:
    corpus = [sit("b", 1, "m2"), sit("a", 1, "m2"), sit("z", 1, "m1"), sit("c", -1, "m1")]
    expected = [("m1", "c"), ("m1", "z"), ("m2", "a"), ("m2", "b")]

    for ordering in (corpus, corpus[::-1], corpus[1:] + corpus[:1]):
        results = retriever.search(sit("q", 0), ordering, ball_x_gap, k=4)

        assert [(r.situation.match_id, r.situation.id) for r in results] == expected


def test_does_not_hardcode_a_distance() -> None:
    corpus = [sit("a", 1), sit("b", 5)]

    def inverted(a: Situation, b: Situation) -> float:
        return 10 - ball_x_gap(a, b)

    results = retriever.search(sit("q", 0), corpus, inverted, k=1)

    assert ids(results) == ["b"]


# --- self-exclusion -------------------------------------------------------------------


def test_query_is_excluded_by_identity() -> None:
    query = sit("s1", 0, "m1")
    corpus = [query, sit("s2", 3, "m1"), sit("s3", 5, "m1")]

    results = retriever.search(query, corpus, ball_x_gap, k=3)

    assert ids(results) == ["s2", "s3"]


def test_exclusion_uses_identity_not_object_or_content() -> None:
    query = sit("s1", 0, "m1")
    same_identity_copy = sit("s1", 0, "m1")
    same_id_other_match = sit("s1", 0, "m2")
    corpus = [same_identity_copy, same_id_other_match]

    results = retriever.search(query, corpus, ball_x_gap, k=5)

    assert [(r.situation.match_id, r.situation.id) for r in results] == [("m2", "s1")]


# --- edge cases ---------------------------------------------------------------------------


def test_empty_corpus_returns_empty_list() -> None:
    results = retriever.search(sit("q"), [], ball_x_gap, k=3)

    assert results == []


def test_corpus_of_only_the_query_returns_empty_list() -> None:
    query = sit("q")

    results = retriever.search(query, [query], ball_x_gap, k=3)

    assert results == []


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3", None])
def test_invalid_k_is_rejected(k) -> None:
    with pytest.raises(ValueError, match="k must be"):
        retriever.search(sit("q"), [sit("a", 1)], ball_x_gap, k=k)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.5])
def test_non_finite_or_negative_distance_is_rejected(bad: float) -> None:
    def broken(a: Situation, b: Situation) -> float:
        return bad if b.id == "bad" else 1.0

    with pytest.raises(ValueError, match=r"'m1', 'bad'"):
        retriever.search(sit("q"), [sit("ok"), sit("bad")], broken, k=1)


def test_duplicate_identities_in_corpus_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        retriever.search(sit("q"), [sit("a", 1), sit("a", 2)], ball_x_gap, k=1)


def test_distance_errors_propagate() -> None:
    nan_ball = sit("gap", 1)
    nan_ball.tracking.ball[0] = np.nan

    with pytest.raises(MissingBallObservationError):
        retriever.search(sit("q", 0), [nan_ball], BallDTWDistance(), k=1)


# --- protocol compatibility -----------------------------------------------------------


def test_satisfies_retriever_and_distance_protocols() -> None:
    r: Retriever = BruteForceRetriever()
    d: DistanceFunction = BallDTWDistance(window=0)

    results = r.search(sit("q", 0), [sit("a", 3)], d, k=1)

    assert isinstance(results[0], SearchResult)
    assert results[0].distance == pytest.approx(3.0)


# --- integration: real Metrica situations ------------------------------------------------


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_top3_neighbours_of_real_situation_with_ball_dtw() -> None:
    from dataset_loaders.sources.metrica import load_match
    from segmentation.possessions import segment_possessions
    from segmentation.situations import extract_situations

    def situations(game: str) -> list[Situation]:
        match = load_match(REAL_GAMES / game)
        windows = extract_situations(segment_possessions(match)).windows
        return sorted((w.situation for w in windows), key=lambda s: s.id)

    # Query from game 1, corpus from game 2 only: neighbours from the query's own match
    # would share players, score state and nearby moments, so they are not an
    # independent check of retrieval quality.
    query = situations("Sample_Game_1")[0]
    corpus = situations("Sample_Game_2")
    distance = BallDTWDistance()

    # Agrees with an independent exhaustive ranking.
    expected = sorted(corpus, key=lambda s: (distance(query, s), s.match_id, s.id))[:3]

    results = BruteForceRetriever().search(query, corpus, distance, k=3)
    distances = [r.distance for r in results]

    print(f"\nquery {query.id}")
    for rank, r in enumerate(results, 1):
        print(f"  {rank}. {r.situation.id}  {r.distance:.3f} m/frame")

    assert len(results) == 3
    assert all(r.situation.match_id == "Sample_Game_2" for r in results)
    assert distances == sorted(distances)
    assert all(math.isfinite(d) and d > 0 for d in distances)
    assert ids(results) == [s.id for s in expected]


# --- batched distances ------------------------------------------------------------------------


class BatchedGap:
    """A distance offering distances_to; records which path the retriever used."""

    def __init__(self) -> None:
        self.batched_calls = 0

    def __call__(self, a: Situation, b: Situation) -> float:
        raise AssertionError("the retriever should use distances_to")

    def distances_to(self, query: Situation, candidates: list[Situation]) -> np.ndarray:
        self.batched_calls += 1
        return np.array([ball_x_gap(query, c) for c in candidates])


def test_batched_distance_gives_the_same_results_in_one_call() -> None:
    corpus = [sit(f"s{i}", x) for i, x in enumerate([3.0, -1.0, 2.0, 2.0, 7.0])]
    query = sit("q", 1.5)
    batched = BatchedGap()

    with_batch = BruteForceRetriever().search(query, [query, *corpus], batched, k=3)
    per_pair = BruteForceRetriever().search(query, [query, *corpus], ball_x_gap, k=3)

    assert batched.batched_calls == 1
    assert [(r.situation.id, r.distance) for r in with_batch] == [
        (r.situation.id, r.distance) for r in per_pair
    ]


def test_batched_distances_are_still_validated() -> None:
    class Negative(BatchedGap):
        def distances_to(self, query: Situation, candidates: list[Situation]) -> np.ndarray:
            return np.full(len(candidates), -1.0)

    with pytest.raises(ValueError, match="expected finite"):
        BruteForceRetriever().search(sit("q"), [sit("a", 1.0)], Negative(), k=1)
