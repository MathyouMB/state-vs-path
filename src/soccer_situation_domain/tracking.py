from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TrackingSequence:
    timestamps: NDArray[np.float64]
    ball: NDArray[np.float64]
    home_players: NDArray[np.float64]
    away_players: NDArray[np.float64]
