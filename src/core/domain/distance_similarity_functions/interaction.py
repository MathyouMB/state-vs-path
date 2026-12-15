"""Interaction-aware DTW distance: the multi-agent features plus local ball-carrier interactions.

Per frame it measures pressure on the ball carrier, teammate support and the nearest opponent's
closing speed, scales each by a local physical range, and runs one DTW over these and the
``MultiAgentDistance`` features. Frames with no confident carrier are masked, never zero-filled.
The interaction features are distances and speeds, which a left-right reflection leaves
unchanged, so the distance is mirror-invariant (``mirror``, D29) through the shape features'
y columns alone.

Definitions, scales and the reasoning behind them: ``docs/methods/interaction.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import Situation, SituationKey, TrackingSequence, situation_key

from .checks import DEFAULT_WINDOW_FRAMES
from .composed import (
    DistanceSpec,
    Dtw,
    FlaggedDtwDistance,
    FrameFlag,
    Representation,
    WeightedGroup,
    possessing_team,
    reference_frame_costs,
    shape_features,
)
from .features import (
    CARRIER_STATUS,
    DEFAULT_MAX_CARRIER_DISTANCE_M,
    DEFAULT_VELOCITY_LAG_FRAMES,
    DEFENSIVE_PRESSURE,
    OFFENSIVE_SUPPORT,
    FeatureGroup,
    feature_columns,
    group_features,
    validated_frames,
)
from .features import CLOSING_SPEED as CLOSING_SPEED_GROUP
from .multi_agent import FEATURES, FeatureWeights, group_columns, multi_agent_spec

# weight name (``InteractionWeights``) -> the feature group it weights
INTERACTION_FEATURE_GROUPS: dict[str, FeatureGroup] = {
    "pressure": DEFENSIVE_PRESSURE,
    "support": OFFENSIVE_SUPPORT,
    "closing_speed": CLOSING_SPEED_GROUP,
}
CARRIER_FEATURES = group_features(list(INTERACTION_FEATURE_GROUPS.values()))
CARRIER_SCALES = {feature.name: feature.scale for feature in CARRIER_FEATURES}

# name -> group
INTERACTION_FEATURES: dict[str, str] = {
    feature.name: weight_name
    for weight_name, group in INTERACTION_FEATURE_GROUPS.items()
    for feature in group.features
}
INTERACTION_FEATURE_NAMES = tuple(INTERACTION_FEATURES)
PRESSURE = INTERACTION_FEATURE_NAMES.index("pressure")
SUPPORT_NEAREST = INTERACTION_FEATURE_NAMES.index("support_nearest")
SUPPORT_MEAN3 = INTERACTION_FEATURE_NAMES.index("support_mean3")
CLOSING_SPEED = INTERACTION_FEATURE_NAMES.index("closing_speed")


@dataclass(frozen=True)
class InteractionScales:
    """Normalisation divisors (reasoning in docs/methods/interaction.md)."""

    pressure_m: float = CARRIER_SCALES["pressure"]
    support_m: float = CARRIER_SCALES["support_nearest"]
    closing_speed_ms: float = CARRIER_SCALES["closing_speed"]

    def __post_init__(self) -> None:
        for scale_field in fields(self):
            scale = getattr(self, scale_field.name)
            if not (np.isfinite(scale) and scale > 0):
                raise ValueError(f"scale {scale_field.name} must be finite and > 0, got {scale!r}")

    def as_array(self) -> NDArray[np.float64]:
        """Divisors in INTERACTION_FEATURE_NAMES order."""
        return np.array([self.pressure_m, self.support_m, self.support_m, self.closing_speed_ms])


@dataclass(frozen=True)
class InteractionWeights:
    """Per-group weights for the interaction groups. Provisional and untuned."""

    pressure: float = 1.0
    support: float = 1.0
    closing_speed: float = 1.0
    carrier_status: float = 0.0  # off by default, kept for ablation

    def __post_init__(self) -> None:
        weights = [getattr(self, weight_field.name) for weight_field in fields(self)]
        if any(not np.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError(f"weights must be finite and >= 0: {self}")


@dataclass(frozen=True)
class InteractionFeatures:
    """Raw per-frame interaction features for one situation."""

    values: NDArray[np.float64]  # (T, 4) in INTERACTION_FEATURE_NAMES order; NaN = undefined
    carrier: NDArray[np.int64]  # (T,) index into the possessing team's observed players; -1
    carrier_distance: NDArray[np.float64]  # (T,) ball to nearest possessing player, metres

    @property
    def assigned(self) -> NDArray[np.bool_]:
        return self.carrier >= 0


def interaction_features(
    tracking: TrackingSequence,
    possessing_team: str,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
) -> InteractionFeatures:
    """Per-frame interaction features (docs/methods/interaction.md). Raises like team_shape_features."""

    frames = validated_frames(tracking, possessing_team, max_carrier_distance, velocity_lag_frames)
    shape_features(frames)  # shared validation (players, completeness)

    values = feature_columns(frames, CARRIER_FEATURES)
    return InteractionFeatures(values, frames.carrier.astype(np.int64), frames.carrier_distance)


INTERACTION_GROUPS = group_columns(list(INTERACTION_FEATURES.values()))


@dataclass(frozen=True)
class InteractionRepresentation(Representation):
    """A ``Representation`` whose columns are the shape features, then the interaction
    features, and whose flags say whether a ball carrier is assigned."""

    @property
    def shape(self) -> NDArray[np.float64]:
        """(T, 13) normalised multi-agent features."""

        return self.features[:, : len(FEATURES)]

    @property
    def interaction(self) -> NDArray[np.float64]:
        """(T, 4) normalised interaction features; NaN = undefined."""

        return self.features[:, len(FEATURES) :]

    @property
    def assigned(self) -> NDArray[np.bool_]:
        assert self.flags is not None  # the interaction distance always has its flag
        return self.flags


def interaction_spec(
    shape_weights: FeatureWeights | None = None,
    interaction_weights: InteractionWeights | None = None,
    scales: InteractionScales | None = None,
    window: int = DEFAULT_WINDOW_FRAMES,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
    mirror_invariant: bool = True,
) -> DistanceSpec:
    """The interaction distance: the multi-agent groups, then the carrier groups, each
    weighted by its ``FeatureWeights`` or ``InteractionWeights`` field and scaled by
    ``InteractionScales``, along a DTW path, with whether a carrier is assigned as the flag."""

    interaction_weights = (
        InteractionWeights() if interaction_weights is None else interaction_weights
    )
    carrier_groups = tuple(
        WeightedGroup(group, getattr(interaction_weights, weight_name))
        for weight_name, group in INTERACTION_FEATURE_GROUPS.items()
    )

    scales = InteractionScales() if scales is None else scales
    divisors = dict(zip(INTERACTION_FEATURE_NAMES, scales.as_array(), strict=True))

    return DistanceSpec(
        name="interaction",
        groups=multi_agent_spec(shape_weights).groups + carrier_groups,
        time=Dtw(window),
        scales={name: float(divisor) for name, divisor in divisors.items()},
        flag=FrameFlag(CARRIER_STATUS.features[0], interaction_weights.carrier_status),
        mirror_invariant=mirror_invariant,
        max_carrier_distance=max_carrier_distance,
        velocity_lag_frames=velocity_lag_frames,
    )


class InteractionAwareDistance(FlaggedDtwDistance):
    """DistanceFunction: one DTW over ball, team shape and carrier interactions, the
    ``interaction_spec`` distance.

    ``possessing_teams`` maps ``situation_key(situation)`` to "Home" or
    "Away", as for MultiAgentDistance. Situations must be orientation-normalised.

    ``cache=True`` remembers each situation's representation by that same key, so
    repeated comparisons (an evaluation scores every situation against thousands of
    others) compute it once. Only use it when the key identifies one fixed situation.

    ``last_frames`` compares only that many frames at the end of each situation; the features
    are still computed from all of it.
    """

    def __init__(
        self,
        possessing_teams: Mapping[SituationKey, str],
        window: int = DEFAULT_WINDOW_FRAMES,
        shape_weights: FeatureWeights | None = None,
        interaction_weights: InteractionWeights | None = None,
        scales: InteractionScales | None = None,
        max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
        velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
        cache: bool = False,
        mirror_invariant: bool = True,
        last_frames: int | None = None,
    ) -> None:
        self.shape_weights = FeatureWeights() if shape_weights is None else shape_weights
        self.interaction_weights = (
            InteractionWeights() if interaction_weights is None else interaction_weights
        )
        self.scales = InteractionScales() if scales is None else scales
        self.max_carrier_distance = max_carrier_distance
        self.velocity_lag_frames = velocity_lag_frames
        self.mirror_invariant = mirror_invariant

        spec = interaction_spec(
            self.shape_weights,
            self.interaction_weights,
            self.scales,
            window,
            max_carrier_distance,
            velocity_lag_frames,
            mirror_invariant,
        )
        super().__init__(spec, possessing_teams, cache=cache, last_frames=last_frames)

    def features(self, situation: Situation) -> InteractionFeatures:
        """Raw interaction features for one situation."""

        return interaction_features(
            situation.tracking,
            possessing_team(self.possessing_teams, situation_key(situation)),
            self.max_carrier_distance,
            self.velocity_lag_frames,
        )

    def representation(self, situation: Situation, role: str = "a") -> InteractionRepresentation:
        representation = super().representation(situation, role)
        assert isinstance(representation, InteractionRepresentation)
        return representation

    def build_representation(self, situation: Situation, role: str) -> InteractionRepresentation:
        representation = super().build_representation(situation, role)
        return InteractionRepresentation(representation.features, representation.flags)

    def frame_costs(
        self, a: InteractionRepresentation, b: InteractionRepresentation
    ) -> NDArray[np.float64]:
        """(n, n) combined per-frame-pair cost (docs/methods/interaction.md)."""

        return reference_frame_costs(a, b, self.spec.cost_terms, self.flag_weight)
