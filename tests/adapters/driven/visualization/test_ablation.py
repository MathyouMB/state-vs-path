import math

import numpy as np

from evaluation import CATEGORIES, TEMPORAL_CONFIGURATIONS
from visualization import ablation_figures
from visualization.ablation import colour_limit, heatmap_cells, selection_steps

TARGETS = ("next_action", "possession_end", "final_third")


def trial_row(
    stage: str, configuration: str, subject: str, mode: str, target: str, status: str
) -> dict[str, str]:
    value = "" if status != "evaluated" else "0.004"
    contribution = "" if status != "evaluated" or mode == "standalone" else "0.002"
    return {
        "stage": stage,
        "configuration": configuration,
        "subject": subject,
        "mode": mode,
        "target": target,
        "status": status,
        "brier_gain": value,
        "log_loss_gain": value,
        "contribution_brier": contribution,
        "contribution_brier_low": contribution and "0.001",
        "contribution_brier_high": contribution and "0.003",
        "contribution_log_loss": contribution,
        "contribution_log_loss_low": contribution and "0.001",
        "contribution_log_loss_high": contribution and "0.003",
    }


def trial_rows() -> list[dict[str, str]]:
    rows = []
    for configuration in TEMPORAL_CONFIGURATIONS:
        for mode in ("standalone", "additive", "removal"):
            for target in TARGETS:
                for category in CATEGORIES:
                    status = (
                        "ineligible"
                        if (configuration, category) == ("current_state", "historical_context")
                        else "evaluated"
                    )
                    rows.append(trial_row("E4a", configuration, category, mode, target, status))
                for groups in CATEGORIES.values():
                    for group in groups:
                        status = (
                            "unsupported"
                            if (group, mode) == ("closing_speed", "standalone")
                            else "evaluated"
                        )
                        rows.append(trial_row("E4b", configuration, group, mode, target, status))
    return rows


SELECTION = {
    "iterations": [
        {
            "iteration": 1,
            "selected_before": ["ball_position"],
            "score_before": 0.1,
            "candidates": [
                {"group": "team_motion", "score": 0.12},
                {"group": "byline", "score": 0.1},
            ],
            "winner": "team_motion",
            "accepted": True,
            "selected_after": ["ball_position", "team_motion"],
        },
        {
            "iteration": 2,
            "selected_before": ["ball_position", "team_motion"],
            "score_before": 0.12,
            "candidates": [{"group": "byline", "score": 0.1205}],
            "winner": "byline",
            "accepted": False,
            "selected_after": ["ball_position", "team_motion"],
        },
    ]
}


def test_selection_steps_follow_the_accepted_winners() -> None:
    steps = selection_steps(SELECTION)

    assert steps == [(["ball_position"], 0.1), (["ball_position", "team_motion"], 0.12)]


def test_heatmap_cells_mark_unsupported_and_ineligible_cells() -> None:
    rows = trial_rows()

    values, marks = heatmap_cells(rows, "standalone", "brier")

    assert values.shape == (29, 9)
    assert set(marks.values()) == {"n/a"}
    assert len(marks) == 9  # closing_speed alone, every configuration and target
    assert np.nanmax(values) == 4.0
    assert colour_limit(rows, ("additive", "removal"), "brier") == 2.0


def test_every_development_figure_is_drawn() -> None:
    references = [
        {
            "configuration": name,
            "reference": "ball_only",
            "target": target,
            "brier_gain": "0.01",
            "log_loss_gain": "0.02",
        }
        for name in TEMPORAL_CONFIGURATIONS
        for target in TARGETS
    ]
    candidates = [
        {
            "configuration": name,
            "iteration": "1",
            "candidate": "team_motion",
            "target": target,
            "brier_gain": "0.02",
            "log_loss_gain": "0.03",
        }
        for name in TEMPORAL_CONFIGURATIONS
        for target in TARGETS
    ]

    figures = ablation_figures(
        trial_rows(), references, dict.fromkeys(TEMPORAL_CONFIGURATIONS, SELECTION), candidates
    )

    assert len(figures) == 2 * 3 + 2 * 3 + 2
    assert {"e4a_additive_brier", "e4b_removal_log_loss", "e4c_selection", "e4c_targets"} <= set(
        figures
    )
    assert not math.isnan(figures["e4c_selection"].axes[0].get_ylim()[0])


def test_the_correction_figures_show_the_corrected_a_beside_b_and_c() -> None:
    configurations = ("instantaneous_state", "history_state", "trajectory")
    rows = [
        {**row, "configuration": "instantaneous_state"}
        for row in trial_rows()
        if row["configuration"] == "current_state"
    ] + [row for row in trial_rows() if row["configuration"] != "current_state"]

    figures = ablation_figures(rows, [], {}, [], configurations)
    values, marks = heatmap_cells(rows, "standalone", "brier", configurations)

    assert {"e4a_additive_brier", "e4b_removal_log_loss"} <= set(figures)
    assert values.shape == (29, 9)
    assert len(marks) == 9
