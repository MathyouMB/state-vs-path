from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

# Every dataset is delivered at this rate (docs/decisions.md, D5).
FRAME_RATE_HZ = 25
FRAME_SECONDS = 1 / FRAME_RATE_HZ  # 0.04 s


@dataclass(frozen=True)
class TrackingSequence:
    timestamps: NDArray[np.float64]
    ball: NDArray[np.float64]
    home_players: NDArray[np.float64]
    away_players: NDArray[np.float64]


def slice_tracking(tracking: TrackingSequence, start: int, stop: int) -> TrackingSequence:
    """Rows [start, stop) of a tracking sequence (views, no copy)."""

    return TrackingSequence(
        timestamps=tracking.timestamps[start:stop],
        ball=tracking.ball[start:stop],
        home_players=tracking.home_players[start:stop],
        away_players=tracking.away_players[start:stop],
    )


def mirrored(tracking: TrackingSequence) -> TrackingSequence:
    """The same tracking reflected across the pitch's long axis (y -> -y)."""

    def flip(values: NDArray[np.float64]) -> NDArray[np.float64]:
        flipped = values.copy()
        flipped[..., 1] = -flipped[..., 1]
        return flipped

    return replace(
        tracking,
        ball=flip(tracking.ball),
        home_players=flip(tracking.home_players),
        away_players=flip(tracking.away_players),
    )
