from dataclasses import dataclass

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
