from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import (
    BallDTWDistance,
    MissingBallObservationError,
    dtw_distance,
)
from distance_similarity_functions.dtw.banded import (
    CANDIDATE_CHUNK,
    KIND_CODES,
    CostTerm,
    band_cells,
    banded_dtw,
    check_term_columns,
    cost_arrays,
    grouped_cost_dtw,
    in_chunks,
)
from distance_similarity_functions.dtw.threads import max_threads
from distance_similarity_functions.multi_agent import dtw_from_cost_matrix
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")
UNKNOWN_KIND: Any = "mean"  # not a TermKind; typed Any so the call below can pass it


def ball_situation(sid: str, ball: np.ndarray) -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )
    return Situation(sid, "M", 1, tracking)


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


def test_band_of_zero_is_the_diagonal() -> None:
    rows, cols = band_cells(5, 0)

    assert rows.tolist() == cols.tolist() == [0, 1, 2, 3, 4]


def test_a_wide_band_is_everything() -> None:
    rows, _ = band_cells(5, 10)

    assert len(rows) == 25


def test_band_cells_reject_bad_arguments() -> None:
    with pytest.raises(ValueError):
        band_cells(0, 1)


@pytest.mark.parametrize("window", [0, 1, 3, 10])
def test_banded_dtw_equals_per_pair_dtw_exactly(window: int) -> None:
    rng = np.random.default_rng(window)
    n, batch = 12, 7
    costs = rng.uniform(0, 5, size=(batch, n, n))
    rows, cols = band_cells(n, window)
    expected = np.array([dtw_from_cost_matrix(c, window) for c in costs])

    batched = banded_dtw(costs[:, rows, cols].T.copy(), n, window)

    np.testing.assert_array_equal(batched, expected)


def test_banded_dtw_checks_the_cost_shape() -> None:
    with pytest.raises(ValueError, match="cost shape"):
        banded_dtw(np.zeros((3, 2)), 4, 1)


def test_ball_distances_to_equals_per_pair_exactly() -> None:
    rng = np.random.default_rng(0)
    query = ball_situation("q", rng.normal(scale=10, size=(30, 2)))
    candidates = [ball_situation(f"c{i}", rng.normal(scale=10, size=(30, 2))) for i in range(9)]

    for window in (0, 4, 10):
        expected = [dtw_distance(query.tracking.ball, c.tracking.ball, window) for c in candidates]

        distances = BallDTWDistance(window=window, mirror_invariant=False).distances_to(
            query, candidates
        )

        np.testing.assert_array_equal(distances, expected)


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

    distances = BallDTWDistance().distances_to(query, [])

    assert distances.shape == (0,)


def test_in_chunks_concatenates_in_order() -> None:
    seen: list[int] = []

    def score(chunk: Sequence[int]) -> NDArray[np.float64]:
        seen.append(len(chunk))
        return np.asarray(chunk, dtype=np.float64) * 2

    out = in_chunks(score, list(range(10)), size=4)

    np.testing.assert_array_equal(out, np.arange(10) * 2.0)
    assert seen == [4, 4, 2]


def test_in_chunks_rejects_an_empty_chunk_size() -> None:
    def score(chunk: Sequence[int]) -> NDArray[np.float64]:
        return np.asarray(chunk, dtype=np.float64)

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

    distances = BallDTWDistance(mirror_invariant=False).distances_to(query, candidates)

    np.testing.assert_array_equal(distances, expected)


def test_banded_dtw_scores_a_candidate_with_any_nan_cost_as_nan() -> None:
    rng = np.random.default_rng(2)
    n, window = 10, 2
    rows, _ = band_cells(n, window)
    cost = rng.uniform(0, 5, size=(len(rows), 3))
    cost[len(rows) // 2, 1] = NAN

    scores = banded_dtw(cost, n, window)

    assert np.isnan(scores[1])
    assert np.isfinite(scores[[0, 2]]).all()


def reference_costs(
    q: NDArray[np.float64],
    c: NDArray[np.float64],
    terms: Sequence[CostTerm],
    q_flags: NDArray[np.bool_] | None = None,
    c_flags: NDArray[np.bool_] | None = None,
    flag_weight: float = 0.0,
) -> NDArray[np.float64]:
    """(n, n) frame costs as CostTerm documents them, written with numpy."""

    total = np.zeros((len(q), len(c)))
    weight = np.zeros_like(total)
    for term in terms:
        diff = q[:, None, list(term.columns)] - c[None, :, list(term.columns)]
        if term.kind == "norm":
            value = np.linalg.norm(diff, axis=-1)
        else:
            value = np.sqrt((diff**2).mean(axis=-1))
        defined = ~np.isnan(value) if term.kind == "rms_if_defined" else np.ones_like(total, bool)
        total += np.where(defined, term.weight * value, 0.0)
        weight += term.weight * defined
    if q_flags is not None and c_flags is not None:
        total += flag_weight * (q_flags[:, None] != c_flags[None, :])
        weight += flag_weight
    result: NDArray[np.float64] = total / weight
    return result


@pytest.mark.parametrize("window", [0, 2, 20])
def test_grouped_cost_dtw_equals_numpy_costs_and_per_pair_dtw_exactly(window: int) -> None:
    rng = np.random.default_rng(window)
    n, features, batch = 15, 7, 9
    q = rng.normal(size=(n, features))
    cands = rng.normal(size=(batch, n, features))
    cands[:, ::4, 5] = NAN  # undefined in some frames: only the rms_if_defined term reads it
    q_flags = rng.random(n) < 0.5
    c_flags = rng.random((batch, n)) < 0.5
    terms = [
        CostTerm((0, 1, 2), 0.5),
        CostTerm((3, 4), 2.0, "norm"),
        CostTerm((5, 6), 1.5, "rms_if_defined"),
    ]
    expected = [
        dtw_from_cost_matrix(reference_costs(q, c, terms, q_flags, f, 0.25), window)
        for c, f in zip(cands, c_flags, strict=True)
    ]

    got = grouped_cost_dtw(
        q,
        np.stack(list(cands), axis=-1),
        terms,
        window,
        query_flags=q_flags,
        candidate_flags=c_flags.T,
        flag_weight=0.25,
    )

    np.testing.assert_array_equal(got, expected)


def test_grouped_cost_dtw_without_flags() -> None:
    rng = np.random.default_rng(3)
    q, cands = rng.normal(size=(8, 3)), rng.normal(size=(4, 8, 3))
    terms = [CostTerm((0, 2), 1.0), CostTerm((1,), 3.0, "norm")]
    expected = [dtw_from_cost_matrix(reference_costs(q, c, terms), 3) for c in cands]

    got = grouped_cost_dtw(q, np.stack(list(cands), axis=-1), terms, 3)

    np.testing.assert_array_equal(got, expected)


def test_grouped_cost_dtw_scores_nan_where_a_counted_term_is_nan() -> None:
    q = np.zeros((6, 2))
    cands = np.zeros((6, 2, 2))
    cands[3, 0, 1] = NAN  # candidate 1, frame 3, column 0

    scores = grouped_cost_dtw(q, cands, [CostTerm((0, 1), 1.0)], 2)

    assert scores[0] == 0.0
    assert np.isnan(scores[1])


def test_grouped_cost_dtw_no_candidates() -> None:
    scores = grouped_cost_dtw(np.zeros((5, 2)), np.zeros((5, 2, 0)), [CostTerm((0,), 1.0)], 1)

    assert scores.shape == (0,)


def test_cost_term_rejects_empty_columns_and_unknown_kinds() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        CostTerm((), 1.0)

    with pytest.raises(ValueError, match="unknown cost term kind"):
        CostTerm((0,), 1.0, UNKNOWN_KIND)


def test_cost_arrays_lay_the_terms_end_to_end() -> None:
    terms = [
        CostTerm((4, 1), 1.0, "norm"),
        CostTerm((0,), 0.5),
        CostTerm((2,), 2, "rms_if_defined"),
    ]

    columns, starts, weights, kinds = cost_arrays(terms)

    assert columns.tolist() == [4, 1, 0, 2]
    assert starts.tolist() == [0, 2, 3, 4]
    assert weights.tolist() == [1.0, 0.5, 2.0]
    assert kinds.tolist() == [KIND_CODES[term.kind] for term in terms]


@pytest.mark.parametrize("column", [-1, 3])
def test_check_term_columns_rejects_a_column_outside_the_features(column: int) -> None:
    terms = [CostTerm((0, 2), 1.0), CostTerm((column,), 1.0)]

    with pytest.raises(ValueError, match="columns must lie"):
        check_term_columns(terms, 3)


def test_grouped_cost_dtw_rejects_bad_inputs() -> None:
    q, cands, terms = np.zeros((5, 2)), np.zeros((5, 2, 3)), [CostTerm((0,), 1.0)]

    with pytest.raises(ValueError, match="candidates"):
        grouped_cost_dtw(q, np.zeros((3, 5, 2)), terms, 1)

    with pytest.raises(ValueError, match="at least one cost term"):
        grouped_cost_dtw(q, cands, [], 1)

    with pytest.raises(ValueError, match="columns must lie"):
        grouped_cost_dtw(q, cands, [CostTerm((2,), 1.0)], 1)

    with pytest.raises(ValueError, match="window"):
        grouped_cost_dtw(q, cands, terms, -1)

    with pytest.raises(ValueError, match="or neither"):
        grouped_cost_dtw(q, cands, terms, 1, query_flags=np.zeros(5, bool))

    with pytest.raises(ValueError, match="expected flags"):
        grouped_cost_dtw(
            q,
            cands,
            terms,
            1,
            query_flags=np.zeros(5, bool),
            candidate_flags=np.zeros((3, 5), bool),
        )


@pytest.mark.parametrize("threads", [2, 3, 8])
@pytest.mark.parametrize("batch", [1, 2, 9, 300])
def test_grouped_cost_dtw_threads_give_identical_scores(threads: int, batch: int) -> None:
    if threads > max_threads():
        pytest.skip(f"this machine has only {max_threads()} threads")
    rng = np.random.default_rng(batch)
    n, features = 12, 6
    q = rng.normal(size=(n, features))
    cands = rng.normal(size=(n, features, batch))
    cands[::3, 5, :] = NAN  # undefined where the rms_if_defined term reads it
    q_flags, c_flags = rng.random(n) < 0.5, rng.random((n, batch)) < 0.5
    terms = [
        CostTerm((0, 1), 1.0),
        CostTerm((2, 3), 0.5, "norm"),
        CostTerm((4, 5), 1.0, "rms_if_defined"),
    ]
    kwargs = {"query_flags": q_flags, "candidate_flags": c_flags, "flag_weight": 0.25}

    one = grouped_cost_dtw(q, cands, terms, 3, **kwargs)
    many = grouped_cost_dtw(q, cands, terms, 3, threads=threads, **kwargs)

    np.testing.assert_array_equal(one, many)


def test_grouped_cost_dtw_rejects_a_bad_thread_count() -> None:
    q, cands, terms = np.zeros((5, 2)), np.zeros((5, 2, 3)), [CostTerm((0,), 1.0)]

    with pytest.raises(ValueError, match="threads"):
        grouped_cost_dtw(q, cands, terms, 3, threads=0)
