"""The ball's highest speed over the last second, in m/s; NaN before the velocity
lag."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import ONE_SECOND_FRAMES, Frames
from distance_similarity_functions.features.scales import FIRM_PASS_MS


class BallPeakSpeedOver1s(Feature):
    """The ball's highest speed over the last second, in m/s; NaN before the velocity
    lag."""

    name = "ball_peak_speed_1s"
    scale = FIRM_PASS_MS
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        speed = np.linalg.norm(frames.ball_velocity, axis=1)
        padded = np.concatenate([np.full(ONE_SECOND_FRAMES - 1, np.nan), speed])
        windows = sliding_window_view(padded, ONE_SECOND_FRAMES)
        peak: NDArray[np.float64] = np.fmax.reduce(windows, axis=1)
        return peak
