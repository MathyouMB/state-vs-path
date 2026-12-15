from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions import (
    NAMED_SPECS,
    DtwDistance,
    distance_from_spec,
    named_distance,
    spec_with,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, CascadeRetriever, Retriever
from nearest_neighbor_retrieval_algorithms.base import SearchResult
from nearest_neighbor_retrieval_algorithms.cascade import SearchStats
from soccer_situation_domain import Situation, TrackingSequence


def ball_situation(sid: str, ball: NDArray[np.float64], match: str = "m1") -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )
    return Situation(id=sid, match_id=match, period=1, tracking=tracking)


def corpus(size: int, seed: int = 0, n: int = 20) -> list[Situation]:
    """Random-walk balls; every fifth one duplicates another in a different match (ties)."""
    rng = np.random.default_rng(seed)
    balls = [np.cumsum(rng.normal(0, 1.0, (n, 2)), axis=0) for _ in range(size)]
    for i in range(0, size, 5):
        balls[i] = balls[(i * 7 + 3) % size].copy()
    return [ball_situation(f"s{i:03d}", b, match=f"m{i % 4}") for i, b in enumerate(balls)]


def as_tuples(results: list[SearchResult]) -> list[tuple[str, str, float]]:
    return [(r.situation.match_id, r.situation.id, r.distance) for r in results]


@pytest.mark.parametrize("batch", [1, 3, 256])
@pytest.mark.parametrize("k", [1, 5, 40, 500])
def test_cascade_equals_brute_force_exactly(batch: int, k: int) -> None:
    situations = corpus(300)
    distance = distance_from_spec(spec_with(NAMED_SPECS["ball"], band_frames=3))

    for query in situations[:12]:
        brute = BruteForceRetriever().search(query, situations, distance, k)
        cascade = CascadeRetriever(batch=batch).search(query, situations, distance, k)

        assert as_tuples(cascade) == as_tuples(brute)


def test_cascade_prunes_and_reports_it() -> None:
    situations = corpus(300)

    results, stats = CascadeRetriever(batch=8).search_with_stats(
        situations[1], situations, named_distance("ball"), k=5
    )

    assert len(results) == 5
    assert stats.candidates == 299
    assert 5 <= stats.scored < stats.candidates
    assert stats.pruned_fraction == pytest.approx(1 - stats.scored / 299)


def test_without_a_bound_it_is_brute_force() -> None:
    situations = corpus(30)

    def ball_gap(a: Situation, b: Situation) -> float:
        return float(np.abs(a.tracking.ball - b.tracking.ball).mean())

    results, stats = CascadeRetriever().search_with_stats(situations[0], situations, ball_gap, 4)
    brute = BruteForceRetriever().search(situations[0], situations, ball_gap, 4)

    assert as_tuples(results) == as_tuples(brute)
    assert stats == SearchStats(candidates=29, scored=29)


def test_it_is_a_retriever_with_brute_force_edge_cases() -> None:
    r: Retriever = CascadeRetriever()
    query = corpus(3)[0]

    from_nothing = r.search(query, [], named_distance("ball"), 3)
    from_itself = r.search(query, [query], named_distance("ball"), 3)

    assert from_nothing == []
    assert from_itself == []


def test_bad_arguments_are_rejected_as_brute_force_rejects_them() -> None:
    r: Retriever = CascadeRetriever()
    query = corpus(3)[0]

    with pytest.raises(ValueError, match="k must be"):
        r.search(query, corpus(3), named_distance("ball"), 0)

    with pytest.raises(ValueError, match="duplicate"):
        r.search(query, [corpus(3)[1], corpus(3)[1]], named_distance("ball"), 1)

    with pytest.raises(ValueError, match="batch"):
        CascadeRetriever(batch=0)


class BadBounds(DtwDistance):
    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        return np.full(len(candidates), np.nan)


def test_a_nan_bound_is_rejected() -> None:
    situations = corpus(5)

    with pytest.raises(ValueError, match="non-NaN"):
        CascadeRetriever().search(situations[0], situations, BadBounds(NAMED_SPECS["ball"]), 2)
