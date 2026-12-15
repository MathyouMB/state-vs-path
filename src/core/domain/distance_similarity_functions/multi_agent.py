"""Multi-agent DTW distance: ball trajectory and team shape under one temporal alignment.

Situations must already be oriented so the team in possession attacks +x (not checked), and
the possessing team is given per situation through ``possessing_teams``. Missing ball or player
observations raise; nothing is interpolated. The distance is mirror-invariant by default
(``mirror``, D29).

Features, scales and completeness rules: ``docs/methods/multi_agent.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import Situation, SituationKey, TrackingSequence

from .checks import DEFAULT_WINDOW_FRAMES
from .composed import DistanceSpec, Dtw, DtwDistance, WeightedGroup, shape_features
from .features import (
    BALL_POSITION,
    DEFENSIVE_LINE,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    FeatureGroup,
    group_features,
    validated_frames,
)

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


def team_shape_features(tracking: TrackingSequence, possessing_team: str) -> NDArray[np.float64]:
    """(T, len(FEATURE_NAMES)) raw features in metres.

    `tracking` must be in canonical coordinates (possessing team attacks +x).
    """

    return shape_features(validated_frames(tracking, possessing_team))


def normalize_features(features: NDArray[np.float64]) -> NDArray[np.float64]:
    normalized: NDArray[np.float64] = features / FEATURE_SCALES
    return normalized


def multi_agent_spec(
    weights: FeatureWeights | None = None,
    window: int = DEFAULT_WINDOW_FRAMES,
    mirror_invariant: bool = True,
) -> DistanceSpec:
    """The multi-agent distance: the ball and team-shape groups, each weighted by its
    ``FeatureWeights`` field, along a DTW path."""

    weights = FeatureWeights() if weights is None else weights
    return DistanceSpec(
        name="multi_agent",
        groups=tuple(
            WeightedGroup(group, getattr(weights, weight_name))
            for weight_name, group in SHAPE_FEATURE_GROUPS.items()
        ),
        time=Dtw(window),
        mirror_invariant=mirror_invariant,
    )


class MultiAgentDistance(DtwDistance):
    """DistanceFunction: DTW over ball + team-shape features (docs/methods/multi_agent.md), the
    ``multi_agent_spec`` distance.

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``situation_key(situation)`` to the team in
    possession, "Home" or "Away". ``last_frames`` compares only that many frames at the end of
    each situation; the features are still computed from all of it.
    """

    def __init__(
        self,
        possessing_teams: Mapping[SituationKey, str],
        window: int = DEFAULT_WINDOW_FRAMES,
        weights: FeatureWeights | None = None,
        cache: bool = False,
        mirror_invariant: bool = True,
        last_frames: int | None = None,
    ) -> None:
        self.weights = FeatureWeights() if weights is None else weights
        self.mirror_invariant = mirror_invariant
        super().__init__(
            multi_agent_spec(self.weights, window, mirror_invariant),
            possessing_teams,
            cache=cache,
            last_frames=last_frames,
        )

    def features(self, situation: Situation) -> NDArray[np.float64]:
        """Normalised (T, F) representation used for the distance (``frame_features``).

        With ``cache=True`` it is computed once per ``(match_id, situation id)`` key; only
        use that when the key identifies one fixed situation (as in an evaluation run).
        """

        return self.frame_features(situation)
