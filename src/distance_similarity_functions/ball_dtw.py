"""Dynamic Time Warping distance between two situations' ball trajectories.

Score definition (kept consistent everywhere):
    score = C / n
where C is the cumulative cost of the optimal DTW alignment, i.e. the sum of
Euclidean distances (metres) between aligned ball positions, and n is the
sequence length. The score is therefore the mean metres per frame along the
alignment: 0 for identical trajectories, d for a stationary ball displaced by
d metres. For equal-length inputs dividing by n is a constant, so rankings are
identical to ranking by cumulative cost.

Constraints:
- Both trajectories must have the same length (e.g. 5 s at 25 Hz = 125 frames).
- Alignment is limited by a Sakoe–Chiba band: frame i may only match frames
  j with |i - j| <= window. window=0 is plain frame-by-frame (lockstep) distance.
- Only ball x, y are used; any further columns (e.g. height) are ignored.
- Missing observations (NaN) are rejected, never interpolated.
- Mirror-invariant by default (``mirror``, D29): the score is the smaller of the DTW
  against the query and against the query reflected left to right (y -> -y).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import FRAME_SECONDS

from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .dtw.lower_bounds import grouped_cost_lower_bounds, query_envelope
from .mirror import nearer, query_versions

DEFAULT_WINDOW_FRAMES = round(0.4 / FRAME_SECONDS)
BALL_Y = 1


def check_window(window: int) -> None:
    """Raise unless ``window`` is a non-negative ``int`` (a ``bool`` is not one)."""

    if isinstance(window, bool) or not isinstance(window, int) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")


def check_last_frames(last_frames: int | None) -> None:
    """Raise unless ``last_frames`` is None (every frame) or at least 1."""

    if last_frames is not None and last_frames < 1:
        raise ValueError(f"last_frames must be None or >= 1, got {last_frames}")


def last_rows[T: np.generic](per_frame: NDArray[T], last_frames: int | None) -> NDArray[T]:
    """The rows of the last ``last_frames`` frames, or every row if it is None."""

    if last_frames is None:
        return per_frame
    if len(per_frame) < last_frames:
        raise ValueError(f"need at least {last_frames} frames, got {len(per_frame)}")
    return per_frame[-last_frames:]


class MissingBallObservationError(ValueError):
    """A trajectory contains NaN ball positions."""


def _validate(trajectory: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    array = np.asarray(trajectory, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"{name}: expected shape (T, 2+) ball positions, got {array.shape}")
    if len(array) == 0:
        raise ValueError(f"{name}: trajectory is empty")
    positions = array[:, :2]
    if np.isnan(positions).any():
        missing = int(np.isnan(positions).any(axis=1).sum())
        raise MissingBallObservationError(f"{name}: {missing} frame(s) have missing ball positions")
    if not np.isfinite(positions).all():
        raise ValueError(f"{name}: trajectory contains infinite values")
    return positions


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
    """Normalised DTW cost (mean metres per frame) between two (T, 2+) trajectories."""

    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")
    a_positions, b_positions = _validate(a, "a"), _validate(b, "b")
    if len(a_positions) != len(b_positions):
        raise ValueError(
            f"trajectories must have equal length, got {len(a_positions)} and {len(b_positions)}"
        )

    cost = np.linalg.norm(a_positions[:, None, :] - b_positions[None, :, :], axis=-1)  # (n, n) m
    return dtw_from_cost_matrix(cost, window)


@dataclass(frozen=True)
class BallDTWDistance:
    """DistanceFunction: DTW over Situation.tracking.ball (see module docstring).

    ``last_frames`` compares only that many frames at the end of each situation.
    """

    window: int = DEFAULT_WINDOW_FRAMES
    mirror_invariant: bool = True
    last_frames: int | None = None

    def __post_init__(self) -> None:
        check_window(self.window)
        check_last_frames(self.last_frames)

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The ball's y column, or none if the distance is not mirror-invariant."""

        return (BALL_Y,) if self.mirror_invariant else ()

    def __call__(self, a: Situation, b: Situation) -> float:
        versions = query_versions(self._positions(a, "a"), self.mirror_columns)
        candidate = self._positions(b, "b")
        return min(dtw_distance(version, candidate, self.window) for version in versions)

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]`` in batched passes (identical values)."""

        if not candidates:
            return self._empty(query)
        versions = query_versions(self.frame_features(query), self.mirror_columns)
        terms = self.cost_terms(versions[0].shape[1])

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            candidate_features = self._stacked(query, batch)
            return nearer(
                [
                    grouped_cost_dtw(version, candidate_features, terms, self.window)
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``lower_bounds``)."""

        if not candidates:
            return self._empty(query)
        versions = query_versions(self.frame_features(query), self.mirror_columns)
        envelopes = [query_envelope(version, self.window) for version in versions]
        terms = self.cost_terms(versions[0].shape[1])

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            candidate_features = self._stacked(query, batch)
            return nearer(
                [
                    grouped_cost_lower_bounds(
                        version, candidate_features, terms, self.window, envelope
                    )
                    for version, envelope in zip(versions, envelopes, strict=True)
                ]
            )

        return in_chunks(chunk, candidates)

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(n, 2+) validated ball positions: the per-frame features of ``cost_terms``."""

        return self._positions(situation, "a")

    def _positions(self, situation: Situation, name: str) -> NDArray[np.float64]:
        return last_rows(_validate(situation.tracking.ball, name), self.last_frames)

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The frame cost: the Euclidean distance between the two ball positions."""

        return [CostTerm(tuple(range(features)), 1.0, "norm")]

    def _empty(self, query: Situation) -> NDArray[np.float64]:
        self._positions(query, "a")
        return np.empty(0)

    def _stacked(self, query: Situation, candidates: Sequence[Situation]) -> NDArray[np.float64]:
        """The candidates' validated ball positions, stacked as (n, 2+, B); each candidate must
        have as many frames as the query."""

        query_ball = self._positions(query, "a")
        stacked = []
        for candidate in candidates:
            candidate_ball = self._positions(candidate, "b")
            if len(candidate_ball) != len(query_ball):
                raise ValueError(
                    "trajectories must have equal length, "
                    f"got {len(query_ball)} and {len(candidate_ball)}"
                )
            stacked.append(candidate_ball)
        return np.stack(stacked, axis=-1)
