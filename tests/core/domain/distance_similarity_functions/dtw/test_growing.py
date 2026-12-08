import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions import CostTerm, empty_edges, grouped_cost_dtw, grow_tables
from distance_similarity_functions.dtw.growing import CORNER

NAN = float("nan")
TERMS = [
    CostTerm((0, 1), 1.0, "norm"),
    CostTerm((2, 3, 4), 0.5),
    CostTerm((5, 6), 1.5, "rms_if_defined"),
]


def sequences(
    seed: int = 0, n: int = 14, batch: int = 9
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    """A query (n, 7) and candidates (n, 7, batch), with undefined values where the
    rms_if_defined term reads them, and per-frame flags."""
    rng = np.random.default_rng(seed)
    query = np.cumsum(rng.normal(0, 1, (n, 7)), axis=0)
    candidates = np.cumsum(rng.normal(0, 1, (n, 7, batch)), axis=0)
    query[::5, 5] = NAN
    candidates[::3, 6, :] = NAN
    return query, candidates, rng.random(n) < 0.5, rng.random((n, batch)) < 0.5


@pytest.mark.parametrize("window", [0, 1, 3, 20])
@pytest.mark.parametrize("flagged", [False, True])
def test_growing_a_frame_at_a_time_equals_dtw_of_the_prefixes_exactly(
    window: int, flagged: bool
) -> None:
    query, candidates, query_flags, candidate_flags = sequences()
    flags = {"flag_weight": 0.25} if flagged else {}
    edges = empty_edges(candidates.shape[2], window)

    for frames in range(1, len(query) + 1):
        first = max(0, edges.frames - window)
        if flagged:
            flags = {
                "query_flags": query_flags[:frames],
                "candidate_flags": candidate_flags[first:frames],
                "flag_weight": 0.25,
            }
        grown = grow_tables(query[:frames], candidates[first:frames], edges, TERMS, window, **flags)
        if flagged:
            flags["candidate_flags"] = candidate_flags[:frames]
        fresh = grouped_cost_dtw(query[:frames], candidates[:frames], TERMS, window, **flags)

        np.testing.assert_array_equal(grown, fresh)
        assert edges.frames == frames


def test_growing_several_frames_at_once_equals_one_at_a_time() -> None:
    query, candidates, _, _ = sequences(seed=1)
    stepped, jumped = empty_edges(9, 2), empty_edges(9, 2)
    for frames in range(1, 6):
        grow_tables(query[:frames], candidates[:frames], stepped, TERMS, 2)
    grow_tables(query[:5], candidates[:5], jumped, TERMS, 2)

    last_stepped = grow_tables(query[:11], candidates[:11], stepped, TERMS, 2)
    last_jumped = grow_tables(query[:11], candidates[:11], jumped, TERMS, 2)

    np.testing.assert_array_equal(stepped.cells, jumped.cells)
    np.testing.assert_array_equal(last_stepped, last_jumped)
    np.testing.assert_array_equal(
        last_stepped, grouped_cost_dtw(query[:11], candidates[:11], TERMS, 2)
    )


def test_threads_give_identical_tables() -> None:
    query, candidates, query_flags, candidate_flags = sequences(seed=2, batch=40)
    one, many = empty_edges(40, 3), empty_edges(40, 3)
    flags = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 0.5}

    single = grow_tables(query, candidates, one, TERMS, 3, **flags)
    parallel = grow_tables(query, candidates, many, TERMS, 3, threads=2, **flags)

    np.testing.assert_array_equal(single, parallel)
    np.testing.assert_array_equal(one.cells, many.cells)


def test_a_nan_frame_cost_makes_the_distance_nan_from_then_on() -> None:
    query, candidates, _, _ = sequences(seed=3, batch=3)
    candidates[6, 0, 1] = NAN  # an always-active column of candidate 1
    edges = empty_edges(3, 1)

    before = grow_tables(query[:6], candidates[:6], edges, TERMS, 1)
    after = grow_tables(query[:8], candidates[:8], edges, TERMS, 1)

    assert np.isfinite(before).all()
    assert np.isnan(after[1]) and np.isfinite(after[[0, 2]]).all()
    assert edges.has_nan.tolist() == [False, True, False]


def test_empty_edges_hold_only_the_origin() -> None:
    edges = empty_edges(2, 3)

    assert edges.cells.shape == (7, 2) and edges.window == 3 and len(edges) == 2
    assert (edges.cells[CORNER] == 0.0).all() and np.isinf(edges.cells[1:]).all()
    assert edges.frames == 0 and not edges.has_nan.any()


def test_joining_tables_keeps_each_table() -> None:
    query, candidates, _, _ = sequences(seed=4, batch=5)
    first, second = empty_edges(2, 2), empty_edges(3, 2)
    first_distances = grow_tables(query[:6], candidates[:6, :, :2], first, TERMS, 2)
    grow_tables(query[:6], candidates[:6, :, 2:], second, TERMS, 2)

    joined = first.joined(second)
    joined_cells = joined.cells.copy()  # growing overwrites them
    grown = grow_tables(query[:7], candidates[:7], joined, TERMS, 2)

    assert len(joined) == 5
    np.testing.assert_array_equal(joined_cells[CORNER, :2] / 6, first_distances)
    np.testing.assert_array_equal(grown, grouped_cost_dtw(query[:7], candidates[:7], TERMS, 2))


def test_grow_tables_rejects_bad_input() -> None:
    query, candidates, _, _ = sequences(seed=5, batch=4)
    edges = empty_edges(4, 2)
    grow_tables(query[:6], candidates[:6], edges, TERMS, 2)

    with pytest.raises(ValueError, match="longer than"):
        grow_tables(query[:6], candidates[:6], edges, TERMS, 2)
    with pytest.raises(ValueError, match="must hold frames 4 to 7"):
        grow_tables(query[:8], candidates[5:8], edges, TERMS, 2)
    with pytest.raises(ValueError, match="window"):
        grow_tables(query[:8], candidates[:8], edges, TERMS, 3)
    with pytest.raises(ValueError, match="expected edges of 3 tables"):
        grow_tables(query[:8], candidates[:8, :, :3], edges, TERMS, 2)
    with pytest.raises(ValueError, match="neither"):
        grow_tables(query[:8], candidates[:8], edges, TERMS, 2, query_flags=np.zeros(8, bool))
    with pytest.raises(ValueError, match="expected flags"):
        grow_tables(
            query[:8],
            candidates[:8],
            edges,
            TERMS,
            2,
            query_flags=np.zeros(8, bool),
            candidate_flags=np.zeros((7, 4), bool),
        )
    with pytest.raises(ValueError, match="columns"):
        grow_tables(query[:8], candidates[:8], edges, [CostTerm((7,), 1.0)], 2)
    with pytest.raises(ValueError, match="threads"):
        grow_tables(query[:8], candidates[:8], edges, TERMS, 2, threads=0)
    with pytest.raises(ValueError, match="same length"):
        edges.joined(empty_edges(1, 2))
