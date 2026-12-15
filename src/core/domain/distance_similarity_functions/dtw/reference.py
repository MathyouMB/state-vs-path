"""DTW over a precomputed cost matrix, one table cell at a time: the reference the batched
kernels are checked against."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.checks import DEFAULT_WINDOW_FRAMES, validated_ball


def dtw_from_cost_matrix(cost: NDArray[np.float64], window: int) -> float:
    """Banded DTW over a precomputed (n, n) frame-cost matrix: total cost divided by n."""

    n = len(cost)
    accumulated = np.full((n + 1, n + 1), np.inf)
    accumulated[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            accumulated[i, j] = cost[i - 1, j - 1] + min(
                accumulated[i - 1, j], accumulated[i, j - 1], accumulated[i - 1, j - 1]
            )

    return float(accumulated[n, n] / n)


def dtw_distance(
    a: NDArray[np.float64], b: NDArray[np.float64], window: int = DEFAULT_WINDOW_FRAMES
) -> float:
    """Normalised DTW cost (mean metres per frame) between two (T, 2+) ball trajectories, pair
    by pair: the ball distance's reference."""

    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")

    a_positions, b_positions = validated_ball(a, "a"), validated_ball(b, "b")
    if len(a_positions) != len(b_positions):
        raise ValueError(
            f"trajectories must have equal length, got {len(a_positions)} and {len(b_positions)}"
        )

    cost = np.linalg.norm(a_positions[:, None, :] - b_positions[None, :, :], axis=-1)  # (n, n) m
    return dtw_from_cost_matrix(cost, window)
