"""Scales and fill values fitted to the corpus, as ``end_state``'s are
(``docs/methods/end_state.md``, "Scales")."""

import numpy as np
from numpy.typing import NDArray

from .composed import DistanceSpec


def fit_state_scales(
    spec: DistanceSpec, raw_states: NDArray[np.float64]
) -> tuple[dict[str, float], dict[str, float]]:
    """`spec`'s scales and the fill values of its carrier features, fitted to raw states, one
    per row in `spec`'s feature order.

    A scale is the feature's standard deviation over the rows where it is defined, and a fill
    value the carrier feature's mean over them, both to two significant figures.
    """

    spreads = np.nanstd(raw_states, axis=0)
    means = np.nanmean(raw_states, axis=0)

    scales = {
        name: _two_significant_figures(spread)
        for name, spread in zip(spec.feature_names, spreads, strict=True)
    }
    fills = {
        feature.name: _two_significant_figures(means[column])
        for column, feature in enumerate(spec.features)
        if feature.undefined_without_carrier
    }

    return scales, fills


def _two_significant_figures(value: float) -> float:
    return float(f"{value:.2g}")
