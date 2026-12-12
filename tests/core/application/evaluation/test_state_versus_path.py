from collections import Counter

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions import (
    DEFAULT_WINDOW_FRAMES,
    BallDTWDistance,
    EndStateDistance,
    InteractionAwareDistance,
    MultiAgentDistance,
)
from evaluation import (
    ALL_METHODS,
    CELLS,
    GRID,
    SIMILARITIES,
    TEMPORALS,
    frames_read,
    gain_table,
    run_grid,
    sanity_pairs,
)
from evaluation.protocol import Forecasts
from evaluation.state_versus_path import (
    Temporal,
    cell_distance,
    cell_name,
    forecast_agreement,
    method_distance,
    neighbour_agreement,
    ranks,
)
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import (
    FRAME_SECONDS,
    HOME,
    PREFIX_SECONDS,
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)

FRAMES = round(PREFIX_SECONDS / FRAME_SECONDS)
PLAYERS = 11


def situation(match: str, number: int, ball: NDArray[np.float64], seed: int = 0) -> Situation:
    """A situation with ``ball`` and two still teams of 11, the home team in possession."""

    rng = np.random.default_rng(seed)
    home = np.repeat(rng.uniform(-40, 0, (1, PLAYERS, 2)), len(ball), axis=0)
    away = np.repeat(rng.uniform(0, 40, (1, PLAYERS, 2)), len(ball), axis=0)
    home[:, 1] = ball  # a carrier on the ball
    tracking = TrackingSequence(np.arange(len(ball)) * FRAME_SECONDS, ball, home, away)
    return Situation(id=f"{match}-{number}", match_id=match, period=1, tracking=tracking)


def still_ball(x: float, y: float = 0.0) -> NDArray[np.float64]:
    return np.tile([x, y], (FRAMES, 1)).astype(np.float64)


def test_each_setting_compares_its_own_frames() -> None:
    compared = {name: comparison.compared_frames(FRAMES) for name, comparison in TEMPORALS.items()}

    assert compared["dtw_full"] == compared["aligned_full"] == range(125)
    assert compared["aligned_last_1s"] == range(100, 125)
    assert compared["aligned_last_0.2s"] == range(120, 125)
    assert compared["last_frame"] == range(124, 125)


def test_only_full_dtw_uses_a_band() -> None:
    bands = {name: comparison.band_frames for name, comparison in TEMPORALS.items()}

    assert bands == {
        "dtw_full": DEFAULT_WINDOW_FRAMES,
        "aligned_full": 0,
        "aligned_last_1s": 0,
        "aligned_last_0.2s": 0,
        "last_frame": 0,
    }


@pytest.mark.parametrize(
    ("similarity", "kind"),
    [
        ("ball", BallDTWDistance),
        ("multi_agent", MultiAgentDistance),
        ("interaction", InteractionAwareDistance),
    ],
)
def test_a_cell_keeps_its_distance_and_changes_only_the_frames(similarity: str, kind: type) -> None:
    teams = {("A", "A-0"): HOME}

    distances = {
        name: method_distance(name, teams) for name in CELLS if name.startswith(f"{similarity}/")
    }

    assert len(distances) == len(TEMPORALS)
    for name, distance in distances.items():
        comparison = TEMPORALS[CELLS[name][1]]
        assert isinstance(distance, kind)
        assert distance.window == comparison.band_frames
        assert distance.last_frames == comparison.last_frames
        assert distance.mirror_invariant
    assert isinstance(method_distance("end_state", teams), EndStateDistance)


def test_the_grid_is_three_similarities_by_four_settings() -> None:
    grid = [CELLS[cell] for cell in GRID]

    assert len(grid) == len(set(grid)) == 12
    assert ALL_METHODS[:12] == GRID
    assert "end_state" in ALL_METHODS


@pytest.mark.parametrize("temporal", ["dtw_full", "aligned_full", "aligned_last_1s", "last_frame"])
def test_a_distance_is_the_mean_frame_cost_whatever_the_frames_compared(
    temporal: Temporal,
) -> None:
    first, second = situation("A", 0, still_ball(0.0)), situation("B", 0, still_ball(3.0))
    distance = cell_distance("ball", temporal, {})

    value = distance(first, second)

    assert value == pytest.approx(3.0)


def test_the_last_second_and_the_last_fifth_of_a_second_see_different_frames() -> None:
    query_ball, candidate_ball = still_ball(0.0), still_ball(0.0)
    candidate_ball[100:120, 0] = 4.0  # differs in the last 1 s, but not in its last 0.2 s
    query, candidate = situation("A", 0, query_ball), situation("B", 0, candidate_ball)

    last_second = cell_distance("ball", "aligned_last_1s", {})(query, candidate)
    last_fifth = cell_distance("ball", "aligned_last_0.2s", {})(query, candidate)

    assert last_second == pytest.approx(4.0 * 20 / 25)
    assert last_fifth == 0.0


def test_the_cells_read_the_last_rows_of_the_whole_situations_features() -> None:
    rng = np.random.default_rng(1)
    situations = [
        situation("A", number, np.cumsum(rng.normal(size=(FRAMES, 2)), axis=0), seed=number)
        for number in range(3)
    ]
    teams = {situation_key(each): HOME for each in situations}

    read = {cell: frames_read(cell, situations, teams) for cell in CELLS}

    for cell, frames in read.items():
        expected = TEMPORALS[CELLS[cell][1]].compared_frames(FRAMES)
        assert frames.situation_frames == (FRAMES, FRAMES)
        assert frames.compared_frames == (expected[0], expected[-1])
        assert frames.rows_read == (len(expected), len(expected))
        assert frames.rows_are_the_last


def test_neighbour_agreement_counts_identical_sets_and_overlap() -> None:
    first = {("Q", "1"): (("A", "1"), ("A", "2")), ("Q", "2"): (("A", "1"), ("A", "2"))}
    second = {("Q", "1"): (("A", "2"), ("A", "1")), ("Q", "2"): (("A", "1"), ("A", "3"))}

    agreement = neighbour_agreement(first, second, k=2)

    assert agreement.queries == 2
    assert agreement.identical_sets == 0.5
    assert agreement.identical_order == 0.0
    assert agreement.mean_overlap == 0.75


def test_forecast_agreement_measures_how_far_apart_two_forecasts_are() -> None:
    keys = (("Q", "1"), ("Q", "2"))
    y = np.array([0, 1])
    first = Forecasts(keys, np.array([[0.5, 0.5], [0.2, 0.8]]), y)
    second = Forecasts(keys, np.array([[0.5, 0.5], [0.4, 0.6]]), y)

    agreement = forecast_agreement(first, second)

    assert agreement.identical == 0.5
    assert agreement.max_abs_difference == pytest.approx(0.2)
    assert agreement.mean_abs_difference == pytest.approx(0.1)


def test_ranks_give_ties_their_mean_rank() -> None:
    values = np.array([3.0, 1.0, 3.0, 2.0])

    ranked = ranks(values)

    assert ranked.tolist() == [2.5, 0.0, 2.5, 1.0]


def test_the_sanity_check_pairs_the_last_second_with_the_last_fifth_of_a_second() -> None:
    pairs = sanity_pairs()

    for similarity in SIMILARITIES:
        last_second = cell_name(similarity, "aligned_last_1s")
        assert (last_second, cell_name(similarity, "aligned_last_0.2s")) in pairs


def labelled_corpus() -> EvaluationCorpus:
    """Three matches of situations whose ball ends on one of two sides, which decides their
    outcomes, so that the last frame is all a distance needs."""

    situations = []
    outcomes = {}
    for match in ("A", "B", "C"):
        for number in range(8):
            side = number % 2
            ball = still_ball(-20.0 + number)
            ball[-1] = [30.0 if side else -30.0, 0.0]
            each = situation(match, number, ball, seed=number)
            situations.append(each)
            outcomes[situation_key(each)] = SituationOutcome(
                next_action=NextAction.SHOT if side else NextAction.PASS,
                possession_end=PossessionEnd.SHOT if side else PossessionEnd.TURNOVER,
                reaches_final_third=bool(side),
            )

    return EvaluationCorpus(
        situations=tuple(situations),
        outcomes=outcomes,
        teams={situation_key(each): HOME for each in situations},
        datasets=dict.fromkeys(("A", "B", "C"), "metrica"),
        excluded_by_match={match: Counter() for match in ("A", "B", "C")},
    )


def test_the_grid_ranks_other_matches_only_and_scores_gains_over_the_base_rate() -> None:
    corpus = labelled_corpus()
    methods = (cell_name("ball", "last_frame"), cell_name("ball", "aligned_full"))

    result = run_grid(corpus, methods, k=3, max_neighbours=6)

    for ranked in result.rankings.values():
        for (match, _), neighbours in ranked.items():
            assert all(neighbour_match != match for neighbour_match, _ in neighbours)
    assert result.gain("final_third", methods[0]) > result.gain("final_third", methods[1])
    assert result.mean_gain(methods[0]) == pytest.approx(
        np.mean([result.gain(target, methods[0]) for target in result.scored])
    )


def test_the_gain_table_bolds_the_best_cell_and_has_a_base_rate_row() -> None:
    corpus = labelled_corpus()
    methods = (cell_name("ball", "last_frame"), cell_name("ball", "aligned_full"))
    result = run_grid(corpus, methods, k=3, max_neighbours=6)

    table = gain_table(result, "final_third")

    best = f"**{result.gain('final_third', methods[0]):+.5f}**"
    assert best in table.splitlines()[2]
    assert table.splitlines()[-1] == "| Global base rate | 0 | 0 | 0 | 0 |"
    assert "not run" in table
