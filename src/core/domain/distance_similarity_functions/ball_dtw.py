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

import numpy as np
from numpy.typing import NDArray

from .checks import DEFAULT_WINDOW_FRAMES, validated_ball
from .composed import DistanceSpec, Dtw, DtwDistance, WeightedGroup
from .dtw.reference import dtw_from_cost_matrix
from .features import BALL_POSITION

UNSCALED = 1.0


def ball_spec(window: int = DEFAULT_WINDOW_FRAMES, mirror_invariant: bool = True) -> DistanceSpec:
    """The ball distance: the Euclidean distance between the two ball positions, in metres,
    along a DTW path."""

    return DistanceSpec(
        name="ball",
        groups=(WeightedGroup(BALL_POSITION),),
        time=Dtw(window),
        frame_cost="euclidean",
        tracking="ball",
        scales={feature.name: UNSCALED for feature in BALL_POSITION.features},
        mirror_invariant=mirror_invariant,
    )


def dtw_distance(
    a: NDArray[np.float64], b: NDArray[np.float64], window: int = DEFAULT_WINDOW_FRAMES
) -> float:
    """Normalised DTW cost (mean metres per frame) between two (T, 2+) trajectories."""

    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")

    a_positions, b_positions = validated_ball(a, "a"), validated_ball(b, "b")
    if len(a_positions) != len(b_positions):
        raise ValueError(
            f"trajectories must have equal length, got {len(a_positions)} and {len(b_positions)}"
        )

    cost = np.linalg.norm(a_positions[:, None, :] - b_positions[None, :, :], axis=-1)  # (n, n) m
    return dtw_from_cost_matrix(cost, window)


class BallDTWDistance(DtwDistance):
    """DistanceFunction: DTW over Situation.tracking.ball (see module docstring), the
    ``ball_spec`` distance.

    ``last_frames`` compares only that many frames at the end of each situation.
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW_FRAMES,
        mirror_invariant: bool = True,
        last_frames: int | None = None,
    ) -> None:
        super().__init__(ball_spec(window, mirror_invariant), last_frames=last_frames)
        self.mirror_invariant = mirror_invariant
