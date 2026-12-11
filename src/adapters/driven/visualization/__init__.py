"""The figures: situations on a pitch, calibration curves and the report's figures."""

from .ablation import report_figures
from .calibration import evaluation_calibration
from .pitch import MAX_NEIGHBOURS_PER_ROW, PanelSpec, comparison_figure

__all__ = [
    "MAX_NEIGHBOURS_PER_ROW",
    "PanelSpec",
    "comparison_figure",
    "evaluation_calibration",
    "report_figures",
]
