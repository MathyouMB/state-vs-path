"""Multi-agent DTW distance: ball trajectory and team shape under one temporal alignment.

Situations must already be oriented so the team in possession attacks +x (not checked), and
the possessing team is given per situation through ``possessing_teams``. Missing ball or player
observations raise; nothing is interpolated. The distance is mirror-invariant by default
(``mirror``, D29).

Features, scales and completeness rules: ``docs/methods/multi_agent.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import Situation, SituationKey, TrackingSequence, situation_key

from .ball_dtw import (
    DEFAULT_WINDOW_FRAMES,
    check_last_frames,
    check_window,
    dtw_from_cost_matrix,
    last_rows,
)
from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .dtw.lower_bounds import grouped_cost_lower_bounds, query_envelope
from .features import (
    BALL_POSITION,
    DEFENSIVE_LINE,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    FeatureGroup,
    Frames,
    feature_columns,
    group_features,
    validated_frames,
)
from .mirror import nearer, query_versions

# weight name (``FeatureWeights``) -> the feature group it weights
SHAPE_FEATURE_GROUPS: dict[str, FeatureGroup] = {
    "ball": BALL_POSITION,
    "centroids": TEAM_CENTROIDS,
    "compactness": TEAM_COMPACTNESS,
    "extent": TEAM_EXTENT,
    "defensive_line": DEFENSIVE_LINE,
}
SHAPE_FEATURES = group_features(list(SHAPE_FEATURE_GROUPS.values()))

# name -> (normalisation scale, group)
FEATURES: dict[str, tuple[float, str]] = {
    feature.name: (feature.scale, weight_name)
    for weight_name, group in SHAPE_FEATURE_GROUPS.items()
    for feature in group.features
}
FEATURE_NAMES = tuple(FEATURES)
FEATURE_SCALES = np.array([scale for scale, _ in FEATURES.values()])
# The features a left-right reflection negates: the y coordinates. The rest are unchanged.
MIRROR_COLUMNS = tuple(column for column, feature in enumerate(SHAPE_FEATURES) if feature.mirrored)


def group_columns(groups_in_order: list[str]) -> dict[str, list[int]]:
    """Each group's column indices, groups in order of first appearance."""

    groups: dict[str, list[int]] = {}
    for column, group in enumerate(groups_in_order):
        groups.setdefault(group, []).append(column)

    return groups


SHAPE_GROUPS = group_columns([group for _, group in FEATURES.values()])


@dataclass(frozen=True)
class FeatureWeights:
    """Per-group weights. Provisional and untuned: every group counts equally."""

    ball: float = 1.0
    centroids: float = 1.0
    compactness: float = 1.0
    extent: float = 1.0
    defensive_line: float = 1.0

    def __post_init__(self) -> None:
        weights = [getattr(self, weight_field.name) for weight_field in fields(self)]
        if any(not np.isfinite(weight) or weight < 0 for weight in weights) or sum(weights) == 0:
            raise ValueError(f"weights must be finite, >= 0 and not all zero: {self}")


def possessing_team(possessing_teams: Mapping[SituationKey, str], key: SituationKey) -> str:
    """The team in possession in situation ``key``; a ``KeyError`` naming it if unknown."""

    if key not in possessing_teams:
        raise KeyError(f"no possessing team for situation {key}")
    return possessing_teams[key]


def team_shape_features(tracking: TrackingSequence, possessing_team: str) -> NDArray[np.float64]:
    """(T, len(FEATURE_NAMES)) raw features in metres.

    `tracking` must be in canonical coordinates (possessing team attacks +x).
    """

    return shape_features(validated_frames(tracking, possessing_team))


def shape_features(frames: Frames) -> NDArray[np.float64]:
    """``team_shape_features`` of `frames`; a ``MissingPlayerObservationError`` if too few
    players are tracked, a ``ValueError`` for infinite positions."""

    features = feature_columns(frames, SHAPE_FEATURES)
    if not np.isfinite(features).all():
        raise ValueError("tracking contains infinite values")

    return features


def normalize_features(features: NDArray[np.float64]) -> NDArray[np.float64]:
    normalized: NDArray[np.float64] = features / FEATURE_SCALES
    return normalized


def _frame_costs(
    a: NDArray[np.float64], b: NDArray[np.float64], weights: FeatureWeights
) -> NDArray[np.float64]:
    """(n, n) weighted mean over groups of per-group RMS differences."""

    total = np.zeros((len(a), len(b)))
    weight_sum = 0.0
    for name, columns in SHAPE_GROUPS.items():
        weight = getattr(weights, name)
        if weight == 0:
            continue

        difference = a[:, None, columns] - b[None, :, columns]
        total += weight * np.sqrt((difference**2).mean(axis=-1))
        weight_sum += weight

    return total / weight_sum


@dataclass(frozen=True)
class MultiAgentDistance:
    """DistanceFunction: DTW over ball + team-shape features (docs/methods/multi_agent.md).

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``situation_key(situation)`` to the team in
    possession, "Home" or "Away". ``last_frames`` compares only that many frames at the end of
    each situation; the features are still computed from all of it.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    weights: FeatureWeights = FeatureWeights()
    cache: bool = False
    mirror_invariant: bool = True
    last_frames: int | None = None
    _memo: dict[SituationKey, NDArray[np.float64]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        check_window(self.window)
        check_last_frames(self.last_frames)

    def features(self, situation: Situation) -> NDArray[np.float64]:
        """Normalised (T, F) representation used for the distance.

        With ``cache=True`` it is computed once per ``(match_id, situation id)`` key; only
        use that when the key identifies one fixed situation (as in an evaluation run).
        """

        key = situation_key(situation)
        team = possessing_team(self.possessing_teams, key)
        if self.cache and key in self._memo:
            return self._memo[key]

        raw = team_shape_features(situation.tracking, team)
        normalized = last_rows(normalize_features(raw), self.last_frames)
        if self.cache:
            self._memo[key] = normalized

        return normalized

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The y-coordinate features, or none if the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    def __call__(self, a: Situation, b: Situation) -> float:
        a_features, b_features = self.features(a), self.features(b)
        if len(a_features) != len(b_features):
            raise ValueError(
                f"situations must have equal length, got {len(a_features)} and {len(b_features)}"
            )

        return min(
            dtw_from_cost_matrix(_frame_costs(version, b_features, self.weights), self.window)
            for version in query_versions(a_features, self.mirror_columns)
        )

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]`` in batched passes (identical values)."""

        if not candidates:
            return self._empty(query)

        versions = query_versions(self.features(query), self.mirror_columns)
        terms = self._cost_terms()

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            candidate_features = self._stacked(query, batch)
            return nearer(
                [
                    grouped_cost_dtw(version, candidate_features, terms, self.window)
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``lower_bounds``)."""

        if not candidates:
            return self._empty(query)

        versions = query_versions(self.features(query), self.mirror_columns)
        envelopes = [query_envelope(version, self.window) for version in versions]
        terms = self._cost_terms()

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            candidate_features = self._stacked(query, batch)
            return nearer(
                [
                    grouped_cost_lower_bounds(
                        version, candidate_features, terms, self.window, envelope
                    )
                    for version, envelope in zip(versions, envelopes, strict=True)
                ]
            )

        return in_chunks(chunk, candidates)

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """The normalised (T, F) features ``cost_terms`` reads (same as ``features``)."""

        return self.features(situation)

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The frame cost over ``frame_features``, which always has len(FEATURES) columns."""

        if features != len(FEATURES):
            raise ValueError(f"expected {len(FEATURES)} feature columns, got {features}")
        return self._cost_terms()

    def _cost_terms(self) -> list[CostTerm]:
        """The frame cost's groups, in the order and with the arithmetic of _frame_costs."""

        return [
            CostTerm(tuple(columns), weight)
            for name, columns in SHAPE_GROUPS.items()
            if (weight := getattr(self.weights, name)) != 0
        ]

    def _empty(self, query: Situation) -> NDArray[np.float64]:
        self.features(query)
        return np.empty(0)

    def _stacked(self, query: Situation, candidates: Sequence[Situation]) -> NDArray[np.float64]:
        """The candidates' features, stacked as (n, F, B); each candidate must have as many
        frames as the query."""

        query_features = self.features(query)
        stacked = []
        for candidate in candidates:
            candidate_features = self.features(candidate)
            if len(candidate_features) != len(query_features):
                raise ValueError(
                    "situations must have equal length, "
                    f"got {len(query_features)} and {len(candidate_features)}"
                )

            stacked.append(candidate_features)

        return np.stack(stacked, axis=-1)
