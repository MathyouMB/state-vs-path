from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import (
    BallDTWDistance,
    MissingBallObservationError,
    dtw_distance,
)
from distance_similarity_functions.banded_dtw import (
    CANDIDATE_CHUNK,
    band_cells,
    banded_dtw,
    in_chunks,
)
from distance_similarity_functions.multi_agent import _dtw
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")


def ball_situation(sid: str, ball: np.ndarray) -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )
    return Situation(sid, "M", 1, tracking)


# --- band cells ------------------------------------------------------------------------------


def test_band_cells_are_the_cells_dtw_visits_in_visiting_order() -> None:
    rows, cols = band_cells(4, 1)
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
    ]


def test_band_of_zero_is_the_diagonal_and_wide_band_is_everything() -> None:
    rows, cols = band_cells(5, 0)
    assert rows.tolist() == cols.tolist() == [0, 1, 2, 3, 4]
    assert len(band_cells(5, 10)[0]) == 25


def test_band_cells_reject_bad_arguments() -> None:
    with pytest.raises(ValueError):
        band_cells(0, 1)


# --- batched recursion equals the per-pair recursion exactly ---------------------------------


@pytest.mark.parametrize("window", [0, 1, 3, 10])
def test_banded_dtw_equals_per_pair_dtw_exactly(window: int) -> None:
    rng = np.random.default_rng(window)
    n, batch = 12, 7
    costs = rng.uniform(0, 5, size=(batch, n, n))
    rows, cols = band_cells(n, window)
    batched = banded_dtw(costs[:, rows, cols].T.copy(), n, window)
    expected = np.array([_dtw(c, window) for c in costs])
    np.testing.assert_array_equal(batched, expected)


def test_banded_dtw_checks_the_cost_shape() -> None:
    with pytest.raises(ValueError, match="cost shape"):
        banded_dtw(np.zeros((3, 2)), 4, 1)


# --- ball distance ---------------------------------------------------------------------------


def test_ball_distances_to_equals_per_pair_exactly() -> None:
    rng = np.random.default_rng(0)
    query = ball_situation("q", rng.normal(scale=10, size=(30, 2)))
    candidates = [ball_situation(f"c{i}", rng.normal(scale=10, size=(30, 2))) for i in range(9)]
    for window in (0, 4, 10):
        fn = BallDTWDistance(window=window)
        expected = [dtw_distance(query.tracking.ball, c.tracking.ball, window) for c in candidates]
        np.testing.assert_array_equal(fn.distances_to(query, candidates), expected)


def test_ball_distances_to_rejects_what_the_pair_distance_rejects() -> None:
    query = ball_situation("q", np.zeros((10, 2)))
    gap = np.zeros((10, 2))
    gap[3] = NAN
    with pytest.raises(MissingBallObservationError):
        BallDTWDistance().distances_to(query, [ball_situation("c", gap)])
    with pytest.raises(ValueError, match="equal length"):
        BallDTWDistance().distances_to(query, [ball_situation("c", np.zeros((11, 2)))])


def test_ball_distances_to_no_candidates() -> None:
    query = ball_situation("q", np.zeros((10, 2)))
    assert BallDTWDistance().distances_to(query, []).shape == (0,)


# --- chunking ---------------------------------------------------------------------------------


def test_in_chunks_concatenates_in_order() -> None:
    seen: list[int] = []

    def score(chunk: Sequence[int]) -> NDArray[np.float64]:
        seen.append(len(chunk))
        return np.asarray(chunk, dtype=np.float64) * 2

    out = in_chunks(score, list(range(10)), size=4)
    np.testing.assert_array_equal(out, np.arange(10) * 2.0)
    assert seen == [4, 4, 2]
    with pytest.raises(ValueError, match="chunk size"):
        in_chunks(score, [1], size=0)


def test_ball_distances_to_across_chunk_boundaries_equals_per_pair() -> None:
    rng = np.random.default_rng(1)
    query = ball_situation("q", rng.normal(scale=10, size=(20, 2)))
    candidates = [
        ball_situation(f"c{i}", rng.normal(scale=10, size=(20, 2)))
        for i in range(CANDIDATE_CHUNK + 37)
    ]
    expected = [dtw_distance(query.tracking.ball, c.tracking.ball) for c in candidates]
    np.testing.assert_array_equal(BallDTWDistance().distances_to(query, candidates), expected)
