import importlib.util
from pathlib import Path

import numpy as np
import pytest

from segmentation.possessions import PossessionSegment, SituationWindow
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import TrackingSequence
from visualization.pitch import X_LIMITS, Y_LIMITS, PanelSpec, draw_pitch, retrieval_figure

ROOT = Path(__file__).resolve().parents[2]
REAL_GAMES = ROOT / "data/raw/metrica/data"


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


# --- pitch -----------------------------------------------------------------------------


def test_draw_pitch_uses_fixed_metric_limits() -> None:
    from matplotlib.figure import Figure

    ax = Figure().subplots()

    draw_pitch(ax)

    assert ax.get_xlim() == pytest.approx(X_LIMITS)
    assert ax.get_ylim() == pytest.approx(Y_LIMITS)
    assert X_LIMITS[0] < -52.5 and X_LIMITS[1] > 52.5
    assert Y_LIMITS[0] < -34 and Y_LIMITS[1] > 34


# --- retrieval figure ---------------------------------------------------------------------


def test_four_panels_with_identical_axes_and_labels() -> None:
    fig = retrieval_figure(
        PanelSpec(window("query"), "Query"),
        [PanelSpec(window(f"n{i}"), f"#{i}", distance=float(i)) for i in (1, 2, 3)],
    )
    axes = [ax for ax in fig.axes if ax.get_visible()]
    titles = [ax.get_title(loc="left") for ax in axes]

    assert len(axes) == 4
    assert all(ax.get_xlim() == pytest.approx(X_LIMITS) for ax in axes)
    assert all(ax.get_ylim() == pytest.approx(Y_LIMITS) for ax in axes)
    assert "Query" in titles[0] and "DTW" not in titles[0]
    for rank, title in enumerate(titles[1:], 1):
        assert f"n{rank}" in title and f"DTW {rank:.2f}" in title
    assert all("period 2" in t and "M" in t for t in titles)


def test_observed_is_solid_and_continuation_is_dashed() -> None:
    w = window("q", n_prefix=125, n_future=50)

    fig = retrieval_figure(PanelSpec(w, "Query"), [])
    solid, dashed = solid_and_dashed(fig.axes[0])

    assert len(solid) == 1 and len(dashed) == 1
    np.testing.assert_allclose(solid[0].get_xdata(), w.situation.tracking.ball[:, 0])
    # continuation starts where the prefix ends, then follows the continuation frames
    np.testing.assert_allclose(dashed[0].get_xdata()[1:], w.continuation.ball[:, 0])
    assert solid[0].get_color() != dashed[0].get_color()


def test_no_continuation_draws_no_dashed_line() -> None:
    fig = retrieval_figure(PanelSpec(window("q", n_future=0), "Query"), [])
    _, dashed = solid_and_dashed(fig.axes[0])

    assert dashed == []


def test_unused_panels_are_hidden() -> None:
    fig = retrieval_figure(PanelSpec(window("q"), "Query"), [PanelSpec(window("a"), "#1", 1.0)])

    assert sum(ax.get_visible() for ax in fig.axes) == 2


def test_too_many_neighbours_are_rejected() -> None:
    with pytest.raises(ValueError, match="at most 3"):
        retrieval_figure(PanelSpec(window("q"), "Query"), [PanelSpec(window("a"), "#1", 1.0)] * 4)


def test_figure_saves_png(tmp_path: Path) -> None:
    out = tmp_path / "fig.png"

    retrieval_figure(PanelSpec(window("q"), "Query"), []).savefig(out)

    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- end to end ------------------------------------------------------------------------------


def load_demo():
    spec = importlib.util.spec_from_file_location(
        "demo_retrieval", ROOT / "scripts/demo_retrieval.py"
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_demo_script_end_to_end(tmp_path: Path, capsys) -> None:
    demo = load_demo()

    out = tmp_path / "demo.png"

    exit_code = demo.main(["--output", str(out)])
    printed = capsys.readouterr().out
    summary = demo.run(output=tmp_path / "again.png")  # reproducible
    distances = [d for _, d in summary["neighbours"]]

    assert exit_code == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Query:  Sample_Game_1-" in printed
    assert printed.count("Sample_Game_2-") == 3
    assert str(out) in printed
    assert summary["query"] in printed
    assert [sid for sid, _ in summary["neighbours"]] == [
        line.split()[1] for line in printed.splitlines() if line.strip().startswith("#")
    ]
    assert distances == sorted(distances)


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_demo_query_id_option(tmp_path: Path, capsys) -> None:
    demo = load_demo()

    chosen = "Sample_Game_1-P2-0210-prefix5s"

    summary = demo.run(output=tmp_path / "q.png", query_id=chosen)

    assert summary["query"] == chosen
    assert len(summary["neighbours"]) == 3


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_demo_rejects_an_unknown_query_id(tmp_path: Path) -> None:
    demo = load_demo()

    with pytest.raises(SystemExit, match="not a valid"):
        demo.run(output=tmp_path / "bad.png", query_id="Sample_Game_1-nope")
