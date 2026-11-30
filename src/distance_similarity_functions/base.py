from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import Situation

from .dtw.banded import CostTerm


class DistanceFunction(Protocol):
    def __call__(
        self,
        a: Situation,
        b: Situation,
    ) -> float: ...


@runtime_checkable
class BatchDistanceFunction(Protocol):
    """A distance that can also score one query against many candidates at once.

    ``distances_to(query, candidates)`` must equal ``[d(query, c) for c in candidates]``;
    retrievers use it, when present, purely for speed.
    """

    def __call__(self, a: Situation, b: Situation) -> float: ...

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...


@runtime_checkable
class LowerBoundedDistance(Protocol):
    """A batch distance that can also bound its distances from below, cheaply.

    ``lower_bounds_to(query, candidates)[i] <= distances_to(query, candidates)[i]`` for
    every candidate; a bound of -inf means "no information". Retrievers use it to skip
    candidates that cannot be among the nearest, without changing the result.
    """

    def __call__(self, a: Situation, b: Situation) -> float: ...

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]: ...


@runtime_checkable
class GroupedCostDistance(Protocol):
    """A distance that is ``dtw.banded.grouped_cost_dtw`` over per-frame features.

    ``d(a, b) == grouped_cost_dtw(fa, fb[..., None], cost_terms(F), window)[0]`` with
    ``fa = frame_features(a)``, ``fb = frame_features(b)`` and F their column count. An
    index can therefore compute every situation's features once and score queries
    against them with the same kernels, and the same values, as ``distances_to``.

    If ``mirror_columns`` is not empty the distance is mirror-invariant (``mirror``): the
    grouped-cost DTW above is taken for the query and for the query with those columns
    negated, and ``d(a, b)`` is the smaller of the two.
    """

    @property
    def window(self) -> int: ...

    @property
    def mirror_columns(self) -> tuple[int, ...]: ...

    def frame_features(self, situation: Situation) -> NDArray[np.float64]: ...

    def cost_terms(self, features: int) -> list[CostTerm]: ...


@runtime_checkable
class FlaggedGroupedCostDistance(GroupedCostDistance, Protocol):
    """A ``GroupedCostDistance`` whose frame cost also compares a per-frame flag.

    ``d(a, b) == grouped_cost_dtw(fa, fb[..., None], cost_terms(F), window,
    query_flags=ga, candidate_flags=gb[:, None], flag_weight=flag_weight)[0]`` with
    ``(fa, ga) = frame_features_and_flags(a)`` and likewise for b. The interaction distance
    is one: its flag is whether someone is on the ball in that frame.
    """

    @property
    def flag_weight(self) -> float: ...

    def frame_features_and_flags(
        self, situation: Situation
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...


class StateTrajectoryDistance(GroupedCostDistance, Protocol):
    """A ``GroupedCostDistance`` of one frame, a state, that a situation has after each of
    its frames: row t of ``state_trajectory(s)`` is ``frame_features(s')[0]`` for ``s'``
    the first t + 1 frames of ``s``. The end-state distance is one."""

    def state_trajectory(self, situation: Situation) -> NDArray[np.float64]: ...
