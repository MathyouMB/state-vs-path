"""DTW over a precomputed cost matrix, one table cell at a time: the reference the batched
kernels are checked against."""

import numpy as np
from numpy.typing import NDArray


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
