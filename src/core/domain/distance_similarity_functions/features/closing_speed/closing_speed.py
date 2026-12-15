"""How fast the defender nearest the ball carrier has closed on them over the velocity
lag, in m/s; NaN without a carrier or before the lag."""

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.features.base import Feature
from distance_similarity_functions.features.frames import Frames
from distance_similarity_functions.features.scales import PLAYER_SPRINT_MS


class ClosingSpeed(Feature):
    """How fast the defender nearest the ball carrier has closed on them over the velocity
    lag, in m/s; NaN without a carrier or before the lag."""

    name = "closing_speed"
    scale = PLAYER_SPRINT_MS
    always_defined = False
    undefined_without_carrier = True

    def values(self, frames: Frames) -> NDArray[np.float64]:
        lag = frames.velocity_lag_frames
        values = np.full(len(frames.carrier_frames), np.nan)
        for row, frame in enumerate(frames.carrier_frames):
            lagged_frame = frame - lag
            if lagged_frame < 0:
                continue

            elapsed = frames.times[frame] - frames.times[lagged_frame]
            if not elapsed > 0:
                raise ValueError(
                    f"timestamps must increase, got {frames.times[lagged_frame]} then "
                    f"{frames.times[frame]}"
                )

            carrier, nearest_opponent = frames.carrier[frame], frames.nearest_opponent[row]
            distance_before = np.linalg.norm(
                frames.defenders[lagged_frame, nearest_opponent]
                - frames.attackers[lagged_frame, carrier]
            )
            distance_now = frames.opponent_distances[row, nearest_opponent]
            values[row] = -(distance_now - distance_before) / elapsed

        return frames.at_carrier_frames(values)
