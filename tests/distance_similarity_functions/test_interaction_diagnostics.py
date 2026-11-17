import importlib.util
from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions.interaction import (
    InteractionAwareDistance,
    InteractionWeights,
)
from distance_similarity_functions.interaction_diagnostics import (
    CATEGORIES,
    GROUPS,
    dtw_path,
    explain,
    group_terms,
)
from distance_similarity_functions.multi_agent import MultiAgentDistance, _dtw
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

ROOT = Path(__file__).resolve().parents[2]
REAL_GAMES = ROOT / "data/raw/metrica/data"
N = 20

HOME = np.array([[-50, 0], [0.5, 0], [3.5, 0], [0.5, 4], [0.5, -5], [-30, 20], [-30, -20]], float)
AWAY = np.array([[50, 0], [3.5, 4], [30, 10], [30, -10], [20, 25], [20, -25], [40, 0]], float)


def situation(sid: str, seed: int = 0, ball=None) -> Situation:
    rng = np.random.default_rng(seed)
    drift = np.cumsum(rng.normal(scale=0.05, size=(N, 7, 2)), axis=0)
    home, away = HOME[None] + drift, AWAY[None] + drift[:, ::-1]
    if ball is None:
        ball = home[:, 1] + rng.normal(scale=0.2, size=(N, 2))  # near the carrier
    seq = TrackingSequence(np.arange(N) * 0.04, np.asarray(ball, float), home, away)
    return Situation(sid, f"{sid}-pos", "M", 1, seq)


def fn(**kwargs) -> InteractionAwareDistance:
    return InteractionAwareDistance({("M", s): "Home" for s in "abc"}, **kwargs)


# --- dtw_path ---------------------------------------------------------------------------------


@pytest.mark.parametrize("window", [0, 1, 3, 10])
def test_dtw_path_matches_distance_dtw(window) -> None:
    cost = np.random.default_rng(window).random((15, 15))
    score, path = dtw_path(cost, window)
    assert score == _dtw(cost, window)
    assert path[0] == (0, 0) and path[-1] == (14, 14)
    steps = np.diff(np.array(path), axis=0)
    assert ((steps >= 0) & (steps <= 1)).all() and (steps.sum(axis=1) > 0).all()
    assert all(abs(i - j) <= window for i, j in path)
    assert sum(cost[i, j] for i, j in path) / 15 == pytest.approx(score)


def test_window_zero_path_is_the_diagonal() -> None:
    _, path = dtw_path(np.random.default_rng(0).random((5, 5)), 0)
    assert path == [(k, k) for k in range(5)]


# --- group terms and contributions -----------------------------------------------------------


def test_group_terms_sum_to_frame_costs() -> None:
    d = fn()
    a, b = situation("a", 0), situation("b", 1)
    terms = group_terms(d, a, b)
    assert set(terms) == set(GROUPS) == set(CATEGORIES)
    np.testing.assert_allclose(
        sum(terms.values()), d.frame_costs(d.representation(a), d.representation(b))
    )


@pytest.mark.parametrize(
    "weights",
    [InteractionWeights(), InteractionWeights(carrier_status=0.0), InteractionWeights(2, 0, 1, 3)],
)
def test_contributions_add_up_to_the_score(weights) -> None:
    d = fn(interaction_weights=weights)
    a, b = situation("a", 0), situation("b", 1)
    ex = explain(d, a, b)
    assert ex.score == pytest.approx(d(a, b))
    assert sum(ex.groups.values()) == pytest.approx(ex.score)
    assert sum(ex.categories.values()) == pytest.approx(ex.score)
    assert all(v >= 0 for v in ex.groups.values())
    for group in ("pressure", "support", "closing_speed", "carrier_status"):
        if getattr(weights, group) == 0:
            assert ex.groups[group] == 0.0


def test_identical_situations_contribute_nothing() -> None:
    a = situation("a", 0)
    ex = explain(fn(), a, a)
    assert ex.score == 0.0 and all(v == 0.0 for v in ex.groups.values())


def test_undefined_interactions_contribute_nothing_and_are_reported() -> None:
    a = situation("a", 0)
    no_carrier = situation("b", 0, ball=np.full((N, 2), [10.0, 30.0]))  # far from everyone
    ex = explain(fn(interaction_weights=InteractionWeights(carrier_status=1.0)), a, no_carrier)
    assert ex.groups["pressure"] == ex.groups["support"] == ex.groups["closing_speed"] == 0.0
    assert ex.shares_undefined["pressure"] == 1.0
    # Every path pair has a carrier on one side only.
    assert ex.groups["carrier_status"] > 0
    with_status = fn(interaction_weights=InteractionWeights(carrier_status=1.0))
    assert sum(ex.groups.values()) == pytest.approx(with_status(a, no_carrier))
    assert explain(fn(), a, no_carrier).groups["carrier_status"] == 0.0  # default weight 0


def test_closing_speed_undefined_share_counts_the_causal_lag() -> None:
    ex = explain(fn(window=0), situation("a", 0), situation("b", 1))
    assigned_both = 1.0 - ex.shares_undefined["pressure"]
    assert ex.shares_undefined["closing_speed"] >= 5 / N  # first 5 frames have no past
    assert ex.shares_undefined["closing_speed"] >= ex.shares_undefined["pressure"]
    assert 0 <= assigned_both <= 1


def test_feature_contributions_split_their_groups_exactly() -> None:
    for weights in (InteractionWeights(), InteractionWeights(2, 1, 0.5, 1)):
        ex = explain(fn(interaction_weights=weights), situation("a", 0), situation("b", 1))
        assert ex.features["pressure"] == pytest.approx(ex.groups["pressure"])
        assert ex.features["closing_speed"] == pytest.approx(ex.groups["closing_speed"])
        assert ex.features["support_nearest"] + ex.features["support_mean3"] == pytest.approx(
            ex.groups["support"]
        )
        assert all(v >= 0 for v in ex.features.values())


def test_support_split_follows_squared_differences() -> None:
    # Only support_nearest differs between the two scenes, so it takes the whole group.
    a = situation("a", 0)
    home = a.tracking.home_players.copy()
    home[:, 2] = home[:, 1] + [1.2, 0.0]  # nearest teammate moves in; mean-3 barely changes
    b = Situation(
        "b",
        "b-pos",
        "M",
        1,
        type(a.tracking)(a.tracking.timestamps, a.tracking.ball, home, a.tracking.away_players),
    )
    ex = explain(fn(window=0), a, b)
    assert ex.features["support_nearest"] > ex.features["support_mean3"] > 0


def test_zero_interaction_weights_leave_only_multi_agent_groups() -> None:
    a, b = situation("a", 0), situation("b", 1)
    ex = explain(fn(interaction_weights=InteractionWeights(0, 0, 0, 0)), a, b)
    assert ex.categories["interaction"] == 0.0
    teams = {("M", "a"): "Home", ("M", "b"): "Home"}
    assert ex.score == pytest.approx(MultiAgentDistance(teams)(a, b))


# --- script ----------------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_diagnostics_script_end_to_end(tmp_path: Path, capsys) -> None:
    spec = importlib.util.spec_from_file_location(
        "diagnose_interaction", ROOT / "scripts/diagnose_interaction.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    out = tmp_path / "diag.png"
    assert script.main(["--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Individual interaction features" in printed

    r = script.run(output=tmp_path / "again.png")
    assert set(r["tops"]) == {"original", "revised", "shape only"}
    for name, top in r["tops"].items():
        assert [r["ranks"][name][s] for s in top] == [1, 2, 3]
    # The original configuration stays reproducible (first-version top 3).
    assert r["tops"]["original"] == [
        "Sample_Game_2-P1-0017-prefix5s",
        "Sample_Game_2-P1-0150-prefix5s",
        "Sample_Game_2-P2-0206-prefix5s",
    ]
    for by_sid in r["explanations"].values():
        for ex in by_sid.values():
            assert sum(ex.groups.values()) == pytest.approx(ex.score)
    for ex in r["explanations"]["revised"].values():
        assert ex.groups["carrier_status"] == 0.0


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_diagnostics_ranker_scores_equal_the_distance() -> None:
    spec = importlib.util.spec_from_file_location(
        "diagnose_interaction", ROOT / "scripts/diagnose_interaction.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    a, b, c = situation("a", 0), situation("b", 1), situation("c", 2)

    class W:  # minimal window stand-in: the ranker only reads .situation
        def __init__(self, sit):
            self.situation = sit

    d = fn()
    ranked = script.Ranker(d, [W(a), W(b), W(c)]).ranking("a", ["b", "c"])
    assert ranked == sorted([(d(a, b), "b"), (d(a, c), "c")])


def load_diagnostics_script():
    spec = importlib.util.spec_from_file_location(
        "diagnose_interaction", ROOT / "scripts/diagnose_interaction.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize(
    ("top", "base", "kind"),
    [
        (["a", "b", "c"], ["a", "b", "c"], "identical"),
        (["b", "a", "c"], ["a", "b", "c"], "reordered"),
        (["a", "b", "d"], ["a", "b", "c"], "different_set"),
        (["d", "e", "f"], ["a", "b", "c"], "different_set"),
    ],
)
def test_compare_top3_separates_reordering_from_replacement(top, base, kind) -> None:
    assert load_diagnostics_script().compare_top3(top, base) == kind


def test_summarise_top3_counts_are_consistent() -> None:
    pairs = [
        (["a", "b", "c"], ["a", "b", "c"]),  # identical
        (["b", "a", "c"], ["a", "b", "c"]),  # reordered
        (["a", "b", "d"], ["a", "b", "c"]),  # different set, overlap 2
        (["d", "e", "f"], ["a", "b", "c"]),  # different set, overlap 0
    ]
    s = load_diagnostics_script().summarise_top3(pairs)
    assert (s["identical"], s["reordered"], s["different_set"]) == (1, 1, 2)
    assert s["any_change"] == s["reordered"] + s["different_set"] == 3
    assert s["same_set"] == s["identical"] + s["reordered"] == 2
    assert s["identical"] + s["reordered"] + s["different_set"] == s["queries"] == 4
    assert s["mean_overlap"] == pytest.approx((3 + 3 + 2 + 0) / 4)
