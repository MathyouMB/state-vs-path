from pathlib import Path

import numpy as np
import pytest

from soccer_situation_domain import (
    Possession,
    PossessionSegment,
    Situation,
    SituationWindow,
    TrackingSequence,
)
from visualization import PanelSpec, comparison_figure
from visualization.pitch import X_LIMITS, Y_LIMITS, draw_pitch


def tracking(ball: np.ndarray) -> TrackingSequence:
    n = len(ball)
    return TrackingSequence(
        timestamps=np.arange(n) * 0.04,
        ball=ball,
        home_players=np.zeros((n, 11, 2)),
        away_players=np.ones((n, 11, 2)),
    )


def window(sid: str, n_prefix: int = 125, n_future: int = 50) -> SituationWindow:
    path = np.column_stack(
        [np.linspace(-20, 20, n_prefix + n_future), np.zeros(n_prefix + n_future)]
    )
    full = tracking(path)
    possession = Possession(id=f"{sid}-pos", match_id="M", period=2, team_id="Home", tracking=full)
    segment = PossessionSegment(possession, 1, n_prefix + n_future, (), "SET PIECE", "BALL OUT")
    situation = Situation(
        id=sid,
        match_id="M",
        period=2,
        tracking=tracking(path[:n_prefix]),
    )
    return SituationWindow(situation, tracking(path[n_prefix:]), segment, 1, n_prefix)


def solid_and_dashed(ax):
    lines = [line for line in ax.get_lines() if len(line.get_xdata()) > 2]
    return [x for x in lines if x.get_linestyle() == "-"], [
        x for x in lines if x.get_linestyle() == "--"
    ]


def test_draw_pitch_uses_fixed_metric_limits() -> None:
    from matplotlib.figure import Figure

    ax = Figure().subplots()

    draw_pitch(ax)

    assert ax.get_xlim() == pytest.approx(X_LIMITS)
    assert ax.get_ylim() == pytest.approx(Y_LIMITS)
    assert X_LIMITS[0] < -52.5 and X_LIMITS[1] > 52.5
    assert Y_LIMITS[0] < -34 and Y_LIMITS[1] > 34


def test_panel_titles_name_the_situation_and_its_distance() -> None:
    neighbours = [PanelSpec(window(f"n{i}"), f"#{i}", distance=float(i)) for i in (1, 2, 3)]

    fig = comparison_figure(PanelSpec(window("query"), "Query"), [("Ball-only", neighbours)])
    titles = [ax.get_title(loc="left") for ax in fig.axes]

    assert len(titles) == 4
    assert "Query" in titles[0] and "DTW" not in titles[0]
    for rank, title in enumerate(titles[1:], 1):
        assert f"n{rank}" in title and f"DTW {rank:.2f}" in title
    assert all("period 2" in t and "M" in t for t in titles)


def test_observed_is_solid_and_continuation_is_dashed() -> None:
    w = window("q", n_prefix=125, n_future=50)

    fig = comparison_figure(PanelSpec(w, "Query"), [("Ball-only", [])])
    solid, dashed = solid_and_dashed(fig.axes[0])

    assert len(solid) == 1 and len(dashed) == 1
    np.testing.assert_allclose(solid[0].get_xdata(), w.situation.tracking.ball[:, 0])
    # continuation starts where the prefix ends, then follows the continuation frames
    np.testing.assert_allclose(dashed[0].get_xdata()[1:], w.continuation.ball[:, 0])
    assert solid[0].get_color() != dashed[0].get_color()


def test_no_continuation_draws_no_dashed_line() -> None:
    fig = comparison_figure(PanelSpec(window("q", n_future=0), "Query"), [("Ball-only", [])])
    _, dashed = solid_and_dashed(fig.axes[0])

    assert dashed == []


def test_figure_saves_png(tmp_path: Path) -> None:
    out = tmp_path / "fig.png"

    comparison_figure(PanelSpec(window("q"), "Query"), [("Ball-only", [])]).savefig(out)

    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
