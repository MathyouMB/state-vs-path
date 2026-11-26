"""Explain an InteractionAwareDistance score: alignment path and per-group contributions.

Read-only diagnostics; nothing here changes how the distance is computed.

The distance is score = C / n, where C is the sum of ``frame_costs`` along the
optimal DTW path. Each frame-pair cost is a weighted mean over groups:

    cost(i, j) = sum_g term_g(i, j),   term_g = w_g m_g(i,j) rms_g(i,j) / sum_h w_h m_h(i,j)

so a group's contribution is the sum of its term along the *same* path, ÷ n.
Contributions add up exactly to the score, and a group that is undefined in a
frame pair (m_g = 0) contributes nothing there while the other groups' shares
grow, which is exactly how the distance itself handles missing features.

Per-feature contributions: a group's RMS combines its features, so its term is
split between them by each feature's share of the squared difference,
d_k^2 / sum_k d_k^2. This is exact (shares sum to 1) and only matters for the
two-feature support group.
"""

from __future__ import annotations

import functools
import operator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.interaction import (
    INTERACTION_FEATURE_NAMES,
    INTERACTION_GROUPS,
    SHAPE_GROUPS,
    InteractionAwareDistance,
    _rms,
)
from soccer_situation_domain.situation import Situation

# Coarse categories for the final score.
CATEGORIES: dict[str, str] = {
    "ball": "ball",
    "centroids": "team shape",
    "compactness": "team shape",
    "extent": "team shape",
    "defensive_line": "team shape",
    "pressure": "interaction",
    "support": "interaction",
    "closing_speed": "interaction",
    "carrier_status": "interaction",
}
GROUPS = tuple(CATEGORIES)


def dtw_path(cost: NDArray[np.float64], window: int) -> tuple[float, list[tuple[int, int]]]:
    """Score and optimal path for the same recursion and tie order as multi_agent._dtw.

    Path is a list of 0-based (i, j) frame pairs from (0, 0) to (n-1, n-1).
    """

    n = len(cost)
    acc = np.full((n + 1, n + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])

    path = [(n - 1, n - 1)]
    i, j = n, n
    while (i, j) != (1, 1):
        # Python's min() keeps the first of equal values: up, left, diagonal.
        steps = [(i - 1, j), (i, j - 1), (i - 1, j - 1)]
        i, j = min(steps, key=lambda s: acc[s])
        path.append((i - 1, j - 1))
    return float(acc[n, n] / n), path[::-1]


def group_terms(
    fn: InteractionAwareDistance, a: Situation, b: Situation
) -> dict[str, NDArray[np.float64]]:
    """{group: (n, n) term_g}; their sum equals ``fn.frame_costs`` for these situations."""

    ra, rb = fn.representation(a), fn.representation(b)
    shape = (len(ra.shape), len(rb.shape))
    weighted: dict[str, NDArray[np.float64]] = {}
    weight = np.zeros(shape)
    for group, cols in SHAPE_GROUPS.items():
        w = getattr(fn.shape_weights, group)
        weighted[group] = w * _rms(ra.shape[:, cols], rb.shape[:, cols])
        weight += w
    for group, cols in INTERACTION_GROUPS.items():
        w = getattr(fn.interaction_weights, group)
        if w == 0:
            weighted[group] = np.zeros(shape)
            continue
        cost = _rms(ra.interaction[:, cols], rb.interaction[:, cols])
        defined = ~np.isnan(cost)
        weighted[group] = np.where(defined, w * cost, 0.0)
        weight += w * defined
    w = fn.interaction_weights.carrier_status
    weighted["carrier_status"] = w * (ra.assigned[:, None] != rb.assigned[None, :])
    weight += w
    return {group: weighted[group] / weight for group in GROUPS}


@dataclass(frozen=True)
class Explanation:
    score: float
    path: list[tuple[int, int]]
    groups: dict[str, float]  # contribution of each group; sums to score
    shares_undefined: dict[str, float]  # fraction of path pairs where the group was dropped
    features: dict[str, float]  # per interaction feature; sums to the interaction groups

    @property
    def categories(self) -> dict[str, float]:
        out = dict.fromkeys(dict.fromkeys(CATEGORIES.values()), 0.0)
        for group, value in self.groups.items():
            out[CATEGORIES[group]] += value
        return out


def explain(fn: InteractionAwareDistance, a: Situation, b: Situation) -> Explanation:
    """Decompose ``fn(a, b)`` into group contributions along its own DTW path."""

    terms = group_terms(fn, a, b)
    total = functools.reduce(operator.add, terms.values())
    score, path = dtw_path(total, fn.window)
    rows, cols = np.array(path).T
    n = len(total)

    ra, rb = fn.representation(a), fn.representation(b)
    undefined, features = {}, {}
    for group, group_cols in INTERACTION_GROUPS.items():
        diff2 = (ra.interaction[rows][:, group_cols] - rb.interaction[cols][:, group_cols]) ** 2
        undefined[group] = float(np.isnan(diff2).any(axis=1).mean())
        total2 = diff2.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(total2 > 0, diff2 / total2, 1.0 / len(group_cols))
        share = np.nan_to_num(share)  # undefined pairs have a zero term anyway
        term = terms[group][rows, cols]
        for k, col in enumerate(group_cols):
            features[INTERACTION_FEATURE_NAMES[col]] = float((term * share[:, k]).sum() / n)
    return Explanation(
        score=score,
        path=path,
        groups={g: float(t[rows, cols].sum() / n) for g, t in terms.items()},
        shares_undefined=undefined,
        features=features,
    )
