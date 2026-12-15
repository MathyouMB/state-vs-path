"""The ball's speed at the first frame that has one (after the velocity lag), in m/s;
NaN before it."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import FIRM_PASS_MS


class StartBallSpeed(Feature):
    """The ball's speed at the first frame that has one (after the velocity lag), in m/s;
    NaN before it."""

    name = "start_ball_speed"
    scale = FIRM_PASS_MS
    always_defined = False

    def values(self, frames: Frames) -> NDArray[np.float64]:
        speed = np.linalg.norm(frames.ball_velocity, axis=1)
        first = frames.velocity_lag_frames
        start = speed[first] if first < len(speed) else np.nan
        return np.where(np.arange(len(speed)) >= first, start, np.nan)
