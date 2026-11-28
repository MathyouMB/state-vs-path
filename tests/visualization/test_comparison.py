import importlib.util
from pathlib import Path

import numpy as np
import pytest

from segmentation.possessions import PossessionSegment, SituationWindow
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import TrackingSequence
from visualization.pitch import X_LIMITS, Y_LIMITS, PanelSpec, comparison_figure

ROOT = Path(__file__).resolve().parents[2]
REAL_GAMES = ROOT / "data/raw/metrica/data"


def window(sid: str, n_prefix: int = 125, n_future: int = 50) -> SituationWindow:
    n = n_prefix + n_future
    path = np.column_stack([np.linspace(-20, 20, n), np.zeros(n)])

    def seq(ball):
        m = len(ball)
        return TrackingSequence(
            np.arange(m) * 0.04, ball, np.zeros((m, 11, 2)), np.ones((m, 11, 2))
        )

    possession = Possession(f"{sid}-pos", "M", 1, "Home", seq(path))
    segment = PossessionSegment(possession, 1, n, (), "SET PIECE", "BALL OUT")
    situation = Situation(sid, "M", 1, seq(path[:n_prefix]))
    return SituationWindow(situation, seq(path[n_prefix:]), segment, 1, n_prefix)


def rows(methods=("Ball-only", "Multi-agent", "Interaction-aware"), k=3):
    return [
        (
            m,
            [
                PanelSpec(window(f"{m}-{i}"), f"{m} #{i}", i / 10, "score {:.4f}")
                for i in range(1, k + 1)
            ],
        )
        for m in methods
    ]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "compare_retrieval", ROOT / "scripts/compare_retrieval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- figure -----------------------------------------------------------------------------------


def test_one_query_and_a_row_per_method() -> None:
    fig = comparison_figure(PanelSpec(window("q"), "Query"), rows())
    visible = [ax for ax in fig.axes if ax.get_visible()]
    titles = [ax.get_title(loc="left") for ax in visible]
    row_labels = [ax.get_ylabel() for ax in visible if ax.get_ylabel()]

    assert len(visible) == 1 + 3 * 3
    assert all(ax.get_xlim() == pytest.approx(X_LIMITS) for ax in visible)
    assert all(ax.get_ylim() == pytest.approx(Y_LIMITS) for ax in visible)
    assert sum("Query" in t for t in titles) == 1  # query shown once
    for method in ("Ball-only", "Multi-agent", "Interaction-aware"):
        method_titles = [t for t in titles if t.startswith(f"{method} #")]
        assert len(method_titles) == 3
        assert all(f"{method}-" in t for t in method_titles)  # situation id shown
    assert "score 0.1000" in titles[1]
    assert row_labels == ["Ball-only", "Multi-agent", "Interaction-aware"]


def test_each_panel_shows_observed_continuation_and_players() -> None:
    fig = comparison_figure(PanelSpec(window("q"), "Query"), rows(k=1))

    for ax in [a for a in fig.axes if a.get_visible()]:
        styles = [ln.get_linestyle() for ln in ax.get_lines() if len(ln.get_xdata()) > 2]

        assert styles.count("-") == 1 and styles.count("--") == 1
        assert len(ax.collections) == 2  # home and away players


def test_short_rows_hide_unused_panels() -> None:
    fig = comparison_figure(PanelSpec(window("q"), "Query"), rows(k=2))

    assert sum(ax.get_visible() for ax in fig.axes) == 1 + 3 * 2


def test_bad_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="at most 3"):
        comparison_figure(PanelSpec(window("q"), "Query"), rows(k=4))

    with pytest.raises(ValueError, match="at least one"):
        comparison_figure(PanelSpec(window("q"), "Query"), [])


# --- script ---------------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_compare_script_end_to_end_and_deterministic(tmp_path: Path, capsys) -> None:
    compare = load_script()
    out = tmp_path / "compare.png"

    exit_code = compare.main(["--output", str(out)])
    printed = capsys.readouterr().out
    again = compare.run(output=tmp_path / "again.png")
    # Same query and corpus as the single-method demo; ball-only matches it exactly.
    demo = compare.demo.run(output=tmp_path / "demo.png")

    assert exit_code == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert set(again["results"]) == set(compare.METHODS)
    for method in compare.METHODS:
        ids = [sid for sid, _ in again["results"][method]]
        assert len(ids) == 3 and all(sid.startswith("Sample_Game_2-") for sid in ids)
        assert all(sid in printed for sid in ids)
        assert f"{method}  (" in printed  # timing line
        distances = [d for _, d in again["results"][method]]
        assert distances == sorted(distances)
    assert again["query"] == demo["query"]
    assert again["corpus_size"] == demo["corpus_size"]
    assert again["results"]["Ball-only"] == demo["neighbours"]
