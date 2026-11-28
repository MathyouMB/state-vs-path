import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.base import FlaggedGroupedCostDistance, LowerBoundedDistance
from distance_similarity_functions.dtw.banded import CostTerm, grouped_cost_dtw
from distance_similarity_functions.dtw.lower_bounds import (
    SAFETY_FACTOR,
    grouped_cost_lower_bounds,
)
from distance_similarity_functions.dtw.threads import max_threads
from distance_similarity_functions.dtw.weighted_mean_bounds import (
    always_active_lower_bounds,
    variable_weight_envelope,
    variable_weight_lower_bounds,
)
from distance_similarity_functions.interaction import InteractionAwareDistance, InteractionWeights
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

# Two always-active groups, then two that count only where both frames define them.
TERMS = [
    CostTerm((0, 1), 1.0),
    CostTerm((2,), 0.5, "norm"),
    CostTerm((3,), 2.0, "rms_if_defined"),
    CostTerm((4, 5), 1.0, "rms_if_defined"),
]


def random_case(
    seed: int, n: int = 16, batch: int = 120, undefined: float = 0.3
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    query = rng.normal(size=(n, 6))
    # candidates from near-copies of the query to unrelated series
    noise = rng.normal(size=(n, 6, batch)) * np.geomspace(1e-4, 2.0, batch)
    candidates = query[:, :, None] + noise
    candidates[..., -30:] += 5.0  # the last 30 are far from the query
    for array in (query[..., None], candidates):  # undefined optional columns, frame by frame
        for cols in ([3], [4, 5]):
            mask = rng.random((n, array.shape[2])) < undefined
            for c in cols:
                array[:, c, :][mask] = np.nan
    return query, candidates, rng.random(n) < 0.5, rng.random((n, batch)) < 0.5


@pytest.mark.parametrize("window", [0, 2, 40])
@pytest.mark.parametrize("flag_weight", [0.0, 1.5])
@pytest.mark.parametrize("undefined", [0.0, 0.4, 1.0])
def test_bound_never_exceeds_the_distance(
    window: int, flag_weight: float, undefined: float
) -> None:
    query, candidates, qf, cf = random_case(window + int(10 * undefined), undefined=undefined)
    args = (query, candidates, TERMS, window)
    kwargs = {"query_flags": qf, "candidate_flags": cf, "flag_weight": flag_weight}

    bounds = variable_weight_lower_bounds(*args, **kwargs)
    exact = grouped_cost_dtw(*args, **kwargs)

    assert (bounds <= exact).all()
    assert (bounds >= 0).all()
    assert (bounds[-30:] > 0.2 * exact[-30:]).all()  # far candidates: not a trivial bound


def test_without_optional_terms_or_flags_it_is_the_plain_bound() -> None:
    query, candidates, _, _ = random_case(3, undefined=0.0)
    plain = TERMS[:2]

    variable = variable_weight_lower_bounds(query, candidates, plain, 2)
    fixed = grouped_cost_lower_bounds(query, candidates, plain, 2)

    np.testing.assert_allclose(variable, fixed, rtol=1e-12)


def test_a_copy_of_the_query_is_bounded_by_zero_and_nan_shape_is_never_pruned() -> None:
    query, _, qf, _ = random_case(4, undefined=0.3)
    candidates = np.stack([query, query], axis=-1)
    candidates[5, 0, 1] = np.nan  # an always-active column: never prune
    flags = np.stack([qf, qf], axis=-1)

    bounds = variable_weight_lower_bounds(
        query, candidates, TERMS, 2, query_flags=qf, candidate_flags=flags, flag_weight=1.0
    )

    assert bounds[0] == 0.0
    assert bounds[1] == -np.inf


def test_an_opposite_carrier_flag_is_counted_and_optional_terms_can_dilute_it() -> None:
    n = 6
    query = np.zeros((n, 6))
    candidates = np.zeros((n, 6, 1))
    qf, cf = np.ones(n, bool), np.zeros((n, 1), bool)  # every candidate frame differs
    shape_only = [CostTerm((0, 1), 1.0), CostTerm((2,), 1.0, "norm")]

    bound = variable_weight_lower_bounds(
        query, candidates, shape_only, 1, query_flags=qf, candidate_flags=cf, flag_weight=2.0
    )
    diluted = variable_weight_lower_bounds(
        query, candidates, TERMS, 1, query_flags=qf, candidate_flags=cf, flag_weight=2.0
    )

    assert bound[0] == pytest.approx(2.0 / 4.0 * SAFETY_FACTOR)  # flag cost 2 over weight 4
    # A zero-valued optional term, defined in both, may be active and lowers the mean.
    assert diluted[0] == pytest.approx(2.0 / (1.0 + 0.5 + 2.0 + 2.0 + 1.0) * SAFETY_FACTOR)


def test_a_term_undefined_everywhere_changes_nothing() -> None:
    query, candidates, _, _ = random_case(5, undefined=0.0)
    query[:, 3] = np.nan
    without = [TERMS[0], TERMS[1], TERMS[3]]

    with_term = variable_weight_lower_bounds(query, candidates, TERMS, 2)
    without_term = variable_weight_lower_bounds(query, candidates, without, 2)

    np.testing.assert_array_equal(with_term, without_term)


def test_a_precomputed_envelope_gives_the_same_bounds() -> None:
    query, candidates, qf, cf = random_case(6)
    envelope = variable_weight_envelope(query, TERMS, 3, qf)
    kwargs = {"query_flags": qf, "candidate_flags": cf, "flag_weight": 1.0}

    precomputed = variable_weight_lower_bounds(
        query, candidates, TERMS, 3, envelope=envelope, **kwargs
    )
    computed = variable_weight_lower_bounds(query, candidates, TERMS, 3, **kwargs)

    np.testing.assert_array_equal(precomputed, computed)


def test_an_envelope_for_other_terms_is_rejected() -> None:
    query, candidates, qf, cf = random_case(6)
    envelope = variable_weight_envelope(query, TERMS, 3, qf)
    kwargs = {"query_flags": qf, "candidate_flags": cf, "flag_weight": 1.0}

    with pytest.raises(ValueError, match="envelope"):
        variable_weight_lower_bounds(query, candidates, TERMS[:2], 3, envelope=envelope, **kwargs)


def test_bad_inputs_are_rejected() -> None:
    query, candidates, qf, cf = random_case(7)

    with pytest.raises(ValueError, match="candidates"):
        variable_weight_lower_bounds(query, candidates[:3], TERMS, 1)

    with pytest.raises(ValueError, match="at least one"):
        variable_weight_lower_bounds(query, candidates, [], 1)

    with pytest.raises(ValueError, match="columns must lie"):
        variable_weight_lower_bounds(query, candidates, [CostTerm((9,), 1.0)], 1)

    with pytest.raises(ValueError, match="or neither"):
        variable_weight_lower_bounds(query, candidates, TERMS, 1, query_flags=qf)

    with pytest.raises(ValueError, match="candidate flags"):
        variable_weight_lower_bounds(
            query, candidates, TERMS, 1, query_flags=qf, candidate_flags=cf[:, :2]
        )

    with pytest.raises(ValueError, match="window"):
        variable_weight_envelope(query, TERMS, -1)


# --- the interaction distance's lower_bounds_to ---------------------------------------------


def players(rng: np.random.Generator, keeper_x: float, n: int) -> NDArray[np.float64]:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (n, 10, 2)), axis=0)
    return np.concatenate([np.tile([keeper_x, 0.0], (n, 1, 1)), outfield], axis=1)


def team_situation(sid: str, seed: int, n: int = 25) -> Situation:
    """The ball follows one attacker for part of the situation (interactions defined there)
    and is loose, far from everyone, for the rest (undefined)."""

    rng = np.random.default_rng(seed)
    home, away = players(rng, -48.0, n), players(rng, 48.0, n)
    ball = home[:, 3] + rng.normal(0, 0.5, (n, 2))
    loose = rng.random(n) < 0.4
    ball[loose] = [60.0, 40.0]
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=home,
        away_players=away,
    )
    return Situation(sid, "M", 1, tracking)


@pytest.mark.parametrize(
    "weights",
    [InteractionWeights(), InteractionWeights(carrier_status=1.0), InteractionWeights(support=0.0)],
)
def test_interaction_lower_bounds_to_never_exceed_distances_to(weights: InteractionWeights) -> None:
    sids = [f"s{i}" for i in range(40)]
    situations = [team_situation(sid, seed) for seed, sid in enumerate(sids)]
    teams = {("M", sid): "Home" for sid in sids}
    fn = InteractionAwareDistance(teams, window=3, interaction_weights=weights)
    query, candidates = situations[0], situations[1:]
    assert np.isnan(fn.representation(query).interaction).any()  # the test covers undefined

    bounds, exact = fn.lower_bounds_to(query, candidates), fn.distances_to(query, candidates)
    empty = fn.lower_bounds_to(query, [])

    assert isinstance(fn, LowerBoundedDistance)
    assert (bounds <= exact).all()
    assert (bounds > 0).any()
    assert empty.shape == (0,)


@pytest.mark.parametrize("threads", [2, 3, 8])
@pytest.mark.parametrize("batch", [0, 1, 7, 120])
def test_threads_give_identical_bounds(threads: int, batch: int) -> None:
    if threads > max_threads():
        pytest.skip(f"this machine has only {max_threads()} threads")
    query, candidates, query_flags, candidate_flags = random_case(threads, batch=batch)
    if batch > 2:
        candidates[2, 0, 1] = np.nan  # an always-active column: never pruned
    kwargs = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 1.5}

    one = variable_weight_lower_bounds(query, candidates, TERMS, 2, **kwargs)
    many = variable_weight_lower_bounds(query, candidates, TERMS, 2, threads=threads, **kwargs)

    np.testing.assert_array_equal(one, many)
    if batch > 2:
        assert many[1] == -np.inf


def test_a_bad_thread_count_is_rejected() -> None:
    query, candidates, query_flags, candidate_flags = random_case(2)
    kwargs = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 1.5}

    with pytest.raises(ValueError, match="threads"):
        variable_weight_lower_bounds(query, candidates, TERMS, 2, threads=0, **kwargs)


def test_interaction_frame_features_flags_and_terms_reproduce_the_distance() -> None:
    sids = [f"s{i}" for i in range(4)]
    situations = [team_situation(sid, seed) for seed, sid in enumerate(sids)]
    teams = {("M", sid): "Home" for sid in sids}

    for weights in (InteractionWeights(), InteractionWeights(carrier_status=1.0, pressure=0.0)):
        fn = InteractionAwareDistance(teams, window=3, interaction_weights=weights)
        assert isinstance(fn, FlaggedGroupedCostDistance)

        (fa, ga), (fb, gb) = (fn.frame_features_and_flags(s) for s in situations[:2])
        features_alone = fn.frame_features(situations[0])
        via_terms = grouped_cost_dtw(
            fa,
            fb[..., None],
            fn.cost_terms(fa.shape[1]),
            fn.window,
            query_flags=ga,
            candidate_flags=gb[:, None],
            flag_weight=fn.flag_weight,
        )

        assert np.array_equal(features_alone, fa, equal_nan=True)
        assert via_terms[0] == fn(situations[0], situations[1])


def test_interaction_cost_terms_need_its_feature_columns() -> None:
    teams = {("M", "s0"): "Home"}

    with pytest.raises(ValueError, match="feature columns"):
        InteractionAwareDistance(teams).cost_terms(13)


@pytest.mark.parametrize("flag_weight", [0.0, 1.5])
@pytest.mark.parametrize("undefined", [0.0, 0.4, 1.0])
def test_the_cheap_always_active_bound_never_exceeds_the_distance(
    flag_weight: float, undefined: float
) -> None:
    query, candidates, query_flags, candidate_flags = random_case(7, undefined=undefined)
    has_flags = flag_weight > 0
    flags = {"query_flags": query_flags, "candidate_flags": candidate_flags} if has_flags else {}
    exact = grouped_cost_dtw(query, candidates, TERMS, 2, flag_weight=flag_weight, **flags)

    cheap = always_active_lower_bounds(
        query, candidates, TERMS, 2, flag_weight=flag_weight, has_flags=has_flags
    )
    threaded = always_active_lower_bounds(
        query, candidates, TERMS, 2, flag_weight=flag_weight, has_flags=has_flags, threads=2
    )

    assert (cheap <= exact).all()
    assert (cheap > 0).any()
    np.testing.assert_array_equal(cheap, threaded)


def test_the_cheap_bound_without_always_active_terms_is_zero() -> None:
    query, candidates, _, _ = random_case(1)
    optional = [t for t in TERMS if t.kind == "rms_if_defined"]

    cheap = always_active_lower_bounds(query, candidates, optional, 2)

    assert (cheap == 0).all()


def test_bounding_some_rows_gives_their_full_run_values() -> None:
    query, candidates, query_flags, candidate_flags = random_case(5)
    kwargs = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 1.5}
    full = variable_weight_lower_bounds(query, candidates, TERMS, 2, **kwargs)
    rows = np.array([7, 0, 119, 7, 42])

    for threads in (1, 2):
        some = variable_weight_lower_bounds(
            query, candidates, TERMS, 2, rows=rows, threads=threads, **kwargs
        )

        np.testing.assert_array_equal(some, full[rows])


def test_bounding_no_rows_gives_nothing() -> None:
    query, candidates, query_flags, candidate_flags = random_case(5)
    kwargs = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 1.5}

    none = variable_weight_lower_bounds(
        query, candidates, TERMS, 2, rows=np.array([], dtype=np.int64), **kwargs
    )

    assert none.shape == (0,)


def test_rows_outside_the_candidates_are_rejected() -> None:
    query, candidates, query_flags, candidate_flags = random_case(5)
    kwargs = {"query_flags": query_flags, "candidate_flags": candidate_flags, "flag_weight": 1.5}

    with pytest.raises(ValueError, match="rows"):
        variable_weight_lower_bounds(query, candidates, TERMS, 2, rows=np.array([120]), **kwargs)
