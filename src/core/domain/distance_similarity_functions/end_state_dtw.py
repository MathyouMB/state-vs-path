"""End-state DTW and the end-state hybrid: ``end_state``'s features followed through the window.

``EndStateDTWDistance`` computes the 37 end-state features after every frame of a situation
(``end_state_trajectory``: row t is the end state of its first t + 1 frames), scales them like
``end_state`` and compares the two sequences under the same banded DTW as the other DTW
distances, with the Euclidean distance between two states as the frame cost. It has the same
features as ``end_state`` and differs only in comparing the whole path under a temporal
alignment instead of the last state alone.

``EndStateHybridDistance`` adds the two: a weighted sum of the end-state distance and the
end-state DTW distance, each divided by its typical size so that the weight means the same
whatever the scales. The end state is the last row of the DTW's sequence, so both parts come
from the same features.

Both are mirror-invariant by default (``mirror``, D29). Why, and how they were evaluated:
``docs/methods/end_state_dtw.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import Situation, SituationKey, situation_key

from .ball_dtw import DEFAULT_WINDOW_FRAMES, check_window
from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .dtw.lower_bounds import grouped_cost_lower_bounds, query_envelope
from .end_state import (
    CORPUS_SCALING,
    FEATURE_NAMES,
    MIN_FRAMES,
    MIRROR_COLUMNS,
    EndStateScaling,
    end_state_trajectory,
    normalize_state,
)
from .mirror import nearer, query_versions
from .multi_agent import possessing_team

# The first row of a trajectory with an end state: before it, the velocities have no lag yet.
FIRST_STATE_ROW = MIN_FRAMES - 1
# The one cost term of both parts: the Euclidean distance between two scaled states.
STATE_DISTANCE = [CostTerm(tuple(range(len(FEATURE_NAMES))), 1.0, "norm")]


def raw_state_sequence(situation: Situation, possessing_team: str) -> NDArray[np.float64]:
    """(T - FIRST_STATE_ROW, len(FEATURE_NAMES)): the raw end state after every frame that has
    one, in the situation's order; the last row is its ``end_state_features``."""

    trajectory = end_state_trajectory(situation.tracking, possessing_team)
    return trajectory[FIRST_STATE_ROW:]


def raw_state_sequences(
    situations: Sequence[Situation], possessing_teams: Mapping[SituationKey, str]
) -> dict[SituationKey, NDArray[np.float64]]:
    """Every situation's ``raw_state_sequence``, by key, to give ``EndStateDTWDistance``."""

    return {
        situation_key(situation): raw_state_sequence(
            situation, possessing_team(possessing_teams, situation_key(situation))
        )
        for situation in situations
    }


@dataclass(frozen=True)
class EndStateDTWDistance:
    """DistanceFunction: banded DTW over two situations' scaled end states after every frame.

    Situations must be in canonical attacking-direction coordinates, and ``possessing_teams``
    maps ``situation_key(situation)`` to the team in possession, as for ``EndStateDistance``.
    ``raw_sequences``, if given, holds ``raw_state_sequence`` already computed, by key. With
    ``cache=True`` each situation's scaled sequence is computed once per key; only use that
    when the key identifies one fixed situation (as in an evaluation run).
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    scaling: EndStateScaling = CORPUS_SCALING
    window: int = DEFAULT_WINDOW_FRAMES
    mirror_invariant: bool = True
    cache: bool = False
    raw_sequences: Mapping[SituationKey, NDArray[np.float64]] | None = field(
        default=None, repr=False
    )
    _memo: dict[SituationKey, NDArray[np.float64]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        check_window(self.window)

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(T - FIRST_STATE_ROW, len(FEATURE_NAMES)): the situation's scaled end states."""

        key = situation_key(situation)
        if self.cache and key in self._memo:
            return self._memo[key]

        if self.raw_sequences is not None and key in self.raw_sequences:
            raw = self.raw_sequences[key]
        else:
            raw = raw_state_sequence(situation, possessing_team(self.possessing_teams, key))

        scaled = normalize_state(raw, self.scaling)
        if self.cache:
            self._memo[key] = scaled

        return scaled

    def fitted_parameters(self) -> dict[str, float]:
        """The scaling, by name."""

        return self.scaling.parameters()

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The y features, or none if the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The Euclidean distance over every end-state feature, as one ``norm`` term."""

        if features != len(FEATURE_NAMES):
            raise ValueError(f"expected {len(FEATURE_NAMES)} feature columns, got {features}")
        return STATE_DISTANCE

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches by the DTW kernel."""

        versions = query_versions(self.frame_features(query), self.mirror_columns)

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self.stacked(versions[0], batch)
            return nearer(
                [
                    grouped_cost_dtw(version, stacked, STATE_DISTANCE, self.window)
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates) if candidates else np.empty(0)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``lower_bounds``)."""

        versions = query_versions(self.frame_features(query), self.mirror_columns)
        envelopes = [query_envelope(version, self.window) for version in versions]

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self.stacked(versions[0], batch)
            return nearer(
                [
                    grouped_cost_lower_bounds(
                        version, stacked, STATE_DISTANCE, self.window, envelope
                    )
                    for version, envelope in zip(versions, envelopes, strict=True)
                ]
            )

        return in_chunks(chunk, candidates) if candidates else np.empty(0)

    def stacked(
        self, query_features: NDArray[np.float64], candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """The candidates' scaled sequences as (n, F, B); each must be as long as the query's."""

        sequences = [self.frame_features(candidate) for candidate in candidates]
        for candidate, sequence in zip(candidates, sequences, strict=True):
            if sequence.shape != query_features.shape:
                raise ValueError(
                    f"{situation_key(candidate)}: {len(sequence)} end states, the query has "
                    f"{len(query_features)} (situations must have equal length)"
                )

        return np.stack(sequences, axis=-1)


@dataclass(frozen=True)
class HybridWeighting:
    """How the hybrid adds its two parts: ``end_state_weight`` on the end-state distance and
    the rest on the DTW, each part first divided by its spread (its typical size)."""

    end_state_weight: float
    end_state_spread: float = 1.0
    dtw_spread: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.end_state_weight <= 1.0:
            raise ValueError(f"end_state_weight must lie in [0, 1], got {self.end_state_weight}")
        if not (self.end_state_spread > 0 and self.dtw_spread > 0):
            raise ValueError("both spreads must be positive")

    @property
    def dtw_weight(self) -> float:
        return 1.0 - self.end_state_weight

    def combine(
        self, end_state: NDArray[np.float64], dtw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The hybrid distance from its two parts (arrays of the same shape)."""

        combined: NDArray[np.float64] = (
            self.end_state_weight * end_state / self.end_state_spread
            + self.dtw_weight * dtw / self.dtw_spread
        )
        return combined

    def parameters(self) -> dict[str, float]:
        return {
            "end_state_weight": self.end_state_weight,
            "end_state_spread": self.end_state_spread,
            "dtw_spread": self.dtw_spread,
        }


def end_state_distances(
    query_features: NDArray[np.float64], stacked: NDArray[np.float64]
) -> NDArray[np.float64]:
    """(B,) the end-state distance from one version of the query's scaled sequence to each of
    the stacked (n, F, B) candidates: the Euclidean distance between their last rows, by the
    same kernel and arithmetic as ``EndStateDistance``."""

    return grouped_cost_dtw(query_features[-1:], stacked[-1:], STATE_DISTANCE, 0)


@dataclass(frozen=True)
class EndStateHybridDistance:
    """DistanceFunction: the ``weighting`` of the end-state distance and the end-state DTW.

    Both parts are computed from ``dtw``'s scaled sequences, so they share its scaling and
    situations. For a mirror-invariant ``dtw`` the query and its mirror image are each scored
    as a whole, and the smaller hybrid distance is kept.
    """

    dtw: EndStateDTWDistance
    weighting: HybridWeighting

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def fitted_parameters(self) -> dict[str, float]:
        """The weighting and the scaling, by name."""

        return {**self.weighting.parameters(), **self.dtw.scaling.parameters()}

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches."""

        return self._scored(query, candidates, self._dtw_distances)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance: the exact end-state part plus
        the DTW part's lower bound."""

        return self._scored(query, candidates, self._dtw_lower_bounds)

    def _scored(
        self,
        query: Situation,
        candidates: Sequence[Situation],
        dtw_part: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    ) -> NDArray[np.float64]:
        versions = query_versions(self.dtw.frame_features(query), self.dtw.mirror_columns)

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self.dtw.stacked(versions[0], batch)
            return nearer(
                [
                    self.weighting.combine(
                        end_state_distances(version, stacked), dtw_part(version, stacked)
                    )
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates) if candidates else np.empty(0)

    def _dtw_distances(
        self, version: NDArray[np.float64], stacked: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return grouped_cost_dtw(version, stacked, STATE_DISTANCE, self.dtw.window)

    def _dtw_lower_bounds(
        self, version: NDArray[np.float64], stacked: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return grouped_cost_lower_bounds(version, stacked, STATE_DISTANCE, self.dtw.window)
