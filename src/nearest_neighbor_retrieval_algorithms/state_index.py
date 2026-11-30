"""An exact k-nearest-neighbour index for a one-frame state distance (``end_state``), for
queries of any length.

``StateIndex.build(distance, situations)`` stores the state every situation has after each
of its frames. ``prefix(frames)`` is a ``FeatureIndex`` over the states after the first
``frames`` frames: the situations cut to a query's length, compared as the query is.

Why it stores every frame: ``docs/methods/precedent_search.md``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.base import StateTrajectoryDistance
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .feature_index import FeatureIndex


class StateIndex:
    """Every stored situation's state after each of its frames, under one distance."""

    def __init__(
        self,
        distance: StateTrajectoryDistance,
        trajectories: NDArray[np.float64],
        keys: Sequence[SituationKey],
        threads: int = 1,
    ) -> None:
        """Use ``build``; this takes the states already laid out as (frames, F, N)."""

        if trajectories.ndim != 3 or trajectories.shape[2] != len(keys):
            raise ValueError(f"expected states (frames, F, {len(keys)}), got {trajectories.shape}")
        self.distance = distance
        self.trajectories = np.ascontiguousarray(trajectories, dtype=np.float64)
        self.keys: tuple[SituationKey, ...] = tuple(keys)
        self.threads = threads
        self._prefixes: dict[int, FeatureIndex] = {}

    @classmethod
    def build(
        cls,
        distance: StateTrajectoryDistance,
        situations: Sequence[Situation],
        threads: int = 1,
    ) -> StateIndex:
        """Compute every situation's states once. Every situation must have the same
        number of frames."""

        if not situations:
            raise ValueError("an index needs at least one situation")
        trajectories: NDArray[np.float64] | None = None
        for column, situation in enumerate(situations):
            trajectory = distance.state_trajectory(situation)
            if trajectories is None:
                trajectories = np.empty((*trajectory.shape, len(situations)))
            elif trajectory.shape != trajectories.shape[:2]:
                raise ValueError(
                    f"{situation_key(situation)}: states {trajectory.shape}, expected "
                    f"{trajectories.shape[:2]} (every situation needs the same length)"
                )
            trajectories[:, :, column] = trajectory
        assert trajectories is not None
        keys = [situation_key(situation) for situation in situations]
        return cls(distance, trajectories, keys, threads)

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def frames(self) -> int:
        """How many frames each stored situation has."""

        return int(self.trajectories.shape[0])

    @property
    def nbytes(self) -> int:
        """Memory held by the stored states."""

        return int(self.trajectories.nbytes)

    def prefix(self, frames: int) -> FeatureIndex:
        """The index of every stored situation's state after its first ``frames`` frames,
        for a query of ``frames`` frames. Each length is made once; the states are shared,
        not copied."""

        if isinstance(frames, bool) or not isinstance(frames, int):
            raise ValueError(f"frames must be an integer, got {frames!r}")
        if not 1 <= frames <= self.frames:
            raise ValueError(f"frames must be in 1..{self.frames}, got {frames}")
        if frames not in self._prefixes:
            states = self.trajectories[frames - 1 : frames]
            if not np.isfinite(states).all():
                raise ValueError(f"the stored situations have no state after {frames} frames")
            self._prefixes[frames] = FeatureIndex(
                self.distance, states, self.keys, threads=self.threads
            )
        return self._prefixes[frames]
