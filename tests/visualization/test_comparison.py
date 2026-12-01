import numpy as np
import pytest

from segmentation.possessions import PossessionSegment
from segmentation.situations import SituationWindow
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import TrackingSequence
from visualization.pitch import X_LIMITS, Y_LIMITS, PanelSpec, comparison_figure


def make_window(
    situation_id: str, prefix_frames: int = 125, future_frames: int = 50
) -> SituationWindow:
    total_frames = prefix_frames + future_frames
    path = np.column_stack([np.linspace(-20, 20, total_frames), np.zeros(total_frames)])

    def make_tracking(ball):
        frames = len(ball)
        return TrackingSequence(
            np.arange(frames) * 0.04, ball, np.zeros((frames, 11, 2)), np.ones((frames, 11, 2))
        )

    possession = Possession(f"{situation_id}-pos", "M", 1, "Home", make_tracking(path))
    segment = PossessionSegment(possession, 1, total_frames, (), "SET PIECE", "BALL OUT")
    situation = Situation(situation_id, "M", 1, make_tracking(path[:prefix_frames]))
    return SituationWindow(
        situation, make_tracking(path[prefix_frames:]), segment, 1, prefix_frames
    )


def rows(methods=("Ball-only", "Multi-agent", "Interaction-aware"), k=3):
    return [
        (
            method,
            [
                PanelSpec(make_window(f"{method}-{i}"), f"{method} #{i}", i / 10, "score {:.4f}")
                for i in range(1, k + 1)
            ],
        )
        for method in methods
    ]


def test_one_query_and_a_row_per_method() -> None:
    fig = comparison_figure(PanelSpec(make_window("q"), "Query"), rows())
    visible = [ax for ax in fig.axes if ax.get_visible()]
    titles = [ax.get_title(loc="left") for ax in visible]
    row_labels = [ax.get_ylabel() for ax in visible if ax.get_ylabel()]

    assert len(visible) == 1 + 3 * 3
    assert all(ax.get_xlim() == pytest.approx(X_LIMITS) for ax in visible)
    assert all(ax.get_ylim() == pytest.approx(Y_LIMITS) for ax in visible)
    assert sum("Query" in title for title in titles) == 1  # query shown once
    for method in ("Ball-only", "Multi-agent", "Interaction-aware"):
        method_titles = [title for title in titles if title.startswith(f"{method} #")]
        assert len(method_titles) == 3
        assert all(f"{method}-" in title for title in method_titles)  # situation id shown
    assert "score 0.1000" in titles[1]
    assert row_labels == ["Ball-only", "Multi-agent", "Interaction-aware"]


def test_each_panel_shows_observed_continuation_and_players() -> None:
    fig = comparison_figure(PanelSpec(make_window("q"), "Query"), rows(k=1))

    for ax in [panel for panel in fig.axes if panel.get_visible()]:
        styles = [line.get_linestyle() for line in ax.get_lines() if len(line.get_xdata()) > 2]

        assert styles.count("-") == 1 and styles.count("--") == 1
        assert len(ax.collections) == 2  # home and away players


def test_short_rows_hide_unused_panels() -> None:
    fig = comparison_figure(PanelSpec(make_window("q"), "Query"), rows(k=2))

    assert sum(ax.get_visible() for ax in fig.axes) == 1 + 3 * 2


def test_bad_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="at most 3"):
        comparison_figure(PanelSpec(make_window("q"), "Query"), rows(k=4))

    with pytest.raises(ValueError, match="at least one"):
        comparison_figure(PanelSpec(make_window("q"), "Query"), [])
