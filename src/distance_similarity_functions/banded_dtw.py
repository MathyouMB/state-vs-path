"""DTW of one query against many candidates at once, inside a Sakoe-Chiba band.

The per-pair DTWs in ``ball_dtw`` and ``multi_agent`` fill an (n+1, n+1) table one cell
at a time in Python. Ranking an evaluation corpus calls that millions of times, so the
distances also offer ``distances_to(query, candidates)``, built on the two helpers here:

- ``band_cells(n, window)``: the (i, j) frame pairs DTW can visit, in the order the
  per-pair loop visits them. Frame costs only need computing for these cells
  (about 2,600 of the 15,625 for n = 125, window = 10).
- ``banded_dtw(cost, n, window)``: the same recursion as the per-pair loop, run once
  per cell for every candidate together (numpy, float64).

The arithmetic per value is unchanged (same additions, same minimum), so the result
equals the per-pair DTW exactly, not just approximately; the tests check equality.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache

import numpy as np
from numpy.typing import NDArray

# Candidates scored per batch. Each candidate's score is independent, so chunking changes
# no value; it caps memory per call (band cells x chunk x features) at about 100 MB.
CANDIDATE_CHUNK = 256


@cache
def band_cells(n: int, window: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """0-based (i, j) frame pairs with |i - j| <= window, in row-major visiting order."""

    if n < 1 or window < 0:
        raise ValueError(f"need n >= 1 and window >= 0, got n={n}, window={window}")
    rows, cols = [], []
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            rows.append(i - 1)
            cols.append(j - 1)
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)


def banded_dtw(cost: NDArray[np.float64], n: int, window: int) -> NDArray[np.float64]:
    """Normalised DTW score per candidate from band costs.

    ``cost`` has shape (cells, B): row c is the frame-pair cost at ``band_cells(n,
    window)[c]`` for each of B candidates. Returns (B,) scores ``C / n``, exactly as
    ``multi_agent._dtw`` / ``ball_dtw.dtw_distance`` would for each candidate.
    """

    rows, cols = band_cells(n, window)
    if cost.ndim != 2 or cost.shape[0] != len(rows):
        raise ValueError(f"expected cost shape ({len(rows)}, B), got {cost.shape}")
    batch = cost.shape[1]
    acc = np.full((n + 1, n + 1, batch), np.inf)
    acc[0, 0] = 0.0
    for c, (i0, j0) in enumerate(zip(rows.tolist(), cols.tolist(), strict=True)):
        i, j = i0 + 1, j0 + 1
        best = np.minimum(np.minimum(acc[i - 1, j], acc[i, j - 1]), acc[i - 1, j - 1])
        acc[i, j] = cost[c] + best
    result: NDArray[np.float64] = acc[n, n] / n
    return result


def in_chunks[T](
    score: Callable[[Sequence[T]], NDArray[np.float64]],
    candidates: Sequence[T],
    size: int = CANDIDATE_CHUNK,
) -> NDArray[np.float64]:
    """``score(candidates)`` computed ``size`` candidates at a time and concatenated."""

    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    if len(candidates) <= size:
        return score(candidates)
    return np.concatenate(
        [score(candidates[i : i + size]) for i in range(0, len(candidates), size)]
    )
