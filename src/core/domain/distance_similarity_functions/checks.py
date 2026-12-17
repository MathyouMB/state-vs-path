"""The checks every distance makes on its settings and on the ball's tracking, and the
last-frames cut."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import FRAME_SECONDS

DEFAULT_WINDOW_FRAMES = round(0.4 / FRAME_SECONDS)


class MissingBallObservationError(ValueError):
    """A trajectory contains NaN ball positions."""


def check_window(window: int) -> None:
    """Raise unless ``window`` is a non-negative ``int`` (a ``bool`` is not one)."""

    if isinstance(window, bool) or not isinstance(window, int) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window!r}")


def check_last_frames(last_frames: int | None) -> None:
    """Raise unless ``last_frames`` is None (every frame) or at least 1."""

    if last_frames is not None and last_frames < 1:
        raise ValueError(f"last_frames must be None or >= 1, got {last_frames}")


def check_feature_frames(feature_frames: int | None, last_frames: int | None) -> None:
    """Raise unless ``feature_frames`` is None (features from every frame) or at least 1 and
    no fewer than the ``last_frames`` compared."""

    if feature_frames is None:
        return
    if feature_frames < 1:
        raise ValueError(f"feature_frames must be None or >= 1, got {feature_frames}")
    if last_frames is None or last_frames > feature_frames:
        raise ValueError(
            f"feature_frames ({feature_frames}) must cover the last_frames compared ({last_frames})"
        )


def last_rows[T: np.generic](per_frame: NDArray[T], last_frames: int | None) -> NDArray[T]:
    """The rows of the last ``last_frames`` frames, or every row if it is None."""

    if last_frames is None:
        return per_frame
    if len(per_frame) < last_frames:
        raise ValueError(f"need at least {last_frames} frames, got {len(per_frame)}")

    return per_frame[-last_frames:]


def validated_ball(trajectory: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """The (T, 2) ball positions of a (T, 2+) trajectory; a ``ValueError`` naming it (`name`)
    for a wrong shape, no frames or infinite values, a ``MissingBallObservationError`` for NaN."""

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
