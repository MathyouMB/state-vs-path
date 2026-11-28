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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.match import AWAY, HOME
from soccer_situation_domain.situation import Situation, SituationKey
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

from .ball_dtw import DEFAULT_WINDOW_FRAMES
from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .dtw.weighted_mean_bounds import (
    VariableWeightEnvelope,
    variable_weight_envelope,
    variable_weight_lower_bounds,
)
from .mirror import mirrored_features, nearer, query_versions
from .multi_agent import (
    FEATURES,
    MIRROR_COLUMNS,
    SHAPE_GROUPS,
    FeatureWeights,
    dtw_from_cost_matrix,
    group_columns,
    normalize_features,
    observed_players,
    team_shape_features,
)

DEFAULT_MAX_CARRIER_DISTANCE_M = 2.0
DEFAULT_VELOCITY_LAG_FRAMES = round(0.2 / FRAME_SECONDS)
SUPPORT_TEAMMATES = 3


# name -> group
INTERACTION_FEATURES: dict[str, str] = {
    "pressure": "pressure",
    "support_nearest": "support",
    "support_mean3": "support",
    "closing_speed": "closing_speed",
}
INTERACTION_FEATURE_NAMES = tuple(INTERACTION_FEATURES)
PRESSURE = INTERACTION_FEATURE_NAMES.index("pressure")
SUPPORT_NEAREST = INTERACTION_FEATURE_NAMES.index("support_nearest")
SUPPORT_MEAN3 = INTERACTION_FEATURE_NAMES.index("support_mean3")
CLOSING_SPEED = INTERACTION_FEATURE_NAMES.index("closing_speed")


@dataclass(frozen=True)
class InteractionScales:
    """Normalisation divisors (reasoning in docs/methods/interaction.md)."""

    pressure_m: float = 10.0
    support_m: float = 20.0
    closing_speed_ms: float = 10.0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"scale {f.name} must be finite and > 0, got {v!r}")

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
        values = [getattr(self, f.name) for f in fields(self)]
        if any(not np.isfinite(v) or v < 0 for v in values):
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

    if not (np.isfinite(max_carrier_distance) and max_carrier_distance > 0):
        raise ValueError(f"max_carrier_distance must be > 0, got {max_carrier_distance!r}")
    if isinstance(velocity_lag_frames, bool) or not isinstance(velocity_lag_frames, int):
        raise ValueError(f"velocity_lag_frames must be an integer, got {velocity_lag_frames!r}")
    if velocity_lag_frames < 1:
        raise ValueError(f"velocity_lag_frames must be >= 1, got {velocity_lag_frames!r}")
    team_shape_features(tracking, possessing_team)  # shared validation (ball, completeness)

    home = observed_players(tracking.home_players, HOME)
    away = observed_players(tracking.away_players, AWAY)
    attackers, defenders = (home, away) if possessing_team == HOME else (away, home)
    ball = np.asarray(tracking.ball, dtype=np.float64)[:, :2]
    times = np.asarray(tracking.timestamps, dtype=np.float64)
    n_frames = len(ball)

    attacker_to_ball = np.linalg.norm(attackers - ball[:, None], axis=-1)  # (T, A)
    nearest_attacker = attacker_to_ball.argmin(axis=1)
    carrier_distance = attacker_to_ball[np.arange(n_frames), nearest_attacker]
    carrier = np.where(carrier_distance <= max_carrier_distance, nearest_attacker, -1)

    values = np.full((n_frames, len(INTERACTION_FEATURE_NAMES)), np.nan)
    for frame in np.flatnonzero(carrier >= 0):
        carrier_index = carrier[frame]
        carrier_position = attackers[frame, carrier_index]
        opponent_distances = np.linalg.norm(defenders[frame] - carrier_position, axis=-1)
        teammates = np.delete(attackers[frame], carrier_index, axis=0)
        teammate_distances = np.sort(np.linalg.norm(teammates - carrier_position, axis=-1))
        nearest_opponent = int(opponent_distances.argmin())
        values[frame, PRESSURE] = opponent_distances[nearest_opponent]
        values[frame, SUPPORT_NEAREST] = teammate_distances[0]
        values[frame, SUPPORT_MEAN3] = teammate_distances[:SUPPORT_TEAMMATES].mean()

        lagged_frame = frame - velocity_lag_frames
        if lagged_frame >= 0:
            elapsed = times[frame] - times[lagged_frame]
            if not elapsed > 0:
                raise ValueError(
                    f"timestamps must increase, got {times[lagged_frame]} then {times[frame]}"
                )
            distance_before = np.linalg.norm(
                defenders[lagged_frame, nearest_opponent] - attackers[lagged_frame, carrier_index]
            )
            distance_now = opponent_distances[nearest_opponent]
            values[frame, CLOSING_SPEED] = -(distance_now - distance_before) / elapsed
    return InteractionFeatures(values, carrier.astype(np.int64), carrier_distance)


INTERACTION_GROUPS = group_columns(list(INTERACTION_FEATURES.values()))


def _rms(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.sqrt(((a[:, None] - b[None, :]) ** 2).mean(axis=-1))


@dataclass(frozen=True)
class _Representation:
    shape: NDArray[np.float64]  # (T, 13) normalised multi-agent features
    interaction: NDArray[np.float64]  # (T, 4) normalised; NaN = undefined
    assigned: NDArray[np.bool_]  # (T,)


@dataclass(frozen=True)
class InteractionAwareDistance:
    """DistanceFunction: one DTW over ball, team shape and carrier interactions.

    ``possessing_teams`` maps ``(situation.match_id, situation.id)`` to "Home" or
    "Away", as for MultiAgentDistance. Situations must be orientation-normalised.

    ``cache=True`` remembers each situation's representation by that same key, so
    repeated comparisons (an evaluation scores every situation against thousands of
    others) compute it once. Only use it when the key identifies one fixed situation.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    shape_weights: FeatureWeights = field(default_factory=FeatureWeights)
    interaction_weights: InteractionWeights = InteractionWeights()
    scales: InteractionScales = InteractionScales()
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES
    cache: bool = False
    mirror_invariant: bool = True
    _memo: dict[SituationKey, _Representation] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 0:
            raise ValueError(f"window must be a non-negative integer, got {self.window!r}")

    def _team(self, situation: Situation) -> str:
        key = (situation.match_id, situation.id)
        if key not in self.possessing_teams:
            raise KeyError(f"no possessing team for situation {key}")
        return self.possessing_teams[key]

    def features(self, situation: Situation) -> InteractionFeatures:
        """Raw interaction features for one situation."""

        return interaction_features(
            situation.tracking,
            self._team(situation),
            self.max_carrier_distance,
            self.velocity_lag_frames,
        )

    def representation(self, situation: Situation) -> _Representation:
        if not self.cache:
            return self._representation(situation)
        key = (situation.match_id, situation.id)
        if key not in self._memo:
            self._memo[key] = self._representation(situation)
        return self._memo[key]

    def _representation(self, situation: Situation) -> _Representation:
        team = self._team(situation)
        inter = self.features(situation)
        return _Representation(
            shape=normalize_features(team_shape_features(situation.tracking, team)),
            interaction=inter.values / self.scales.as_array(),
            assigned=inter.assigned,
        )

    def frame_costs(self, a: _Representation, b: _Representation) -> NDArray[np.float64]:
        """(n, n) combined per-frame-pair cost (docs/methods/interaction.md)."""

        total = np.zeros((len(a.shape), len(b.shape)))
        weight = np.zeros_like(total)
        for group, cols in SHAPE_GROUPS.items():
            w = getattr(self.shape_weights, group)
            total += w * _rms(a.shape[:, cols], b.shape[:, cols])
            weight += w
        for group, cols in INTERACTION_GROUPS.items():
            w = getattr(self.interaction_weights, group)
            if w == 0:
                continue
            cost = _rms(a.interaction[:, cols], b.interaction[:, cols])  # NaN if undefined
            defined = ~np.isnan(cost)
            total += np.where(defined, w * cost, 0.0)
            weight += w * defined
        w = self.interaction_weights.carrier_status
        total += w * (a.assigned[:, None] != b.assigned[None, :])
        weight += w
        return total / weight

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The shape features' y columns (they come first in ``frame_features``), or none if
        the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    def __call__(self, a: Situation, b: Situation) -> float:
        ra, rb = self.representation(a), self.representation(b)
        if len(ra.shape) != len(rb.shape):
            raise ValueError(
                f"situations must have equal length, got {len(ra.shape)} and {len(rb.shape)}"
            )
        versions = [ra]
        if self.mirror_invariant:
            versions.append(replace(ra, shape=mirrored_features(ra.shape, MIRROR_COLUMNS)))
        return min(
            dtw_from_cost_matrix(self.frame_costs(version, rb), self.window) for version in versions
        )

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]`` in batched passes (identical values)."""

        if not candidates:
            return self._empty(query)
        query_features, query_flags = self.frame_features_and_flags(query)
        versions = query_versions(query_features, self.mirror_columns)
        terms = self.cost_terms(query_features.shape[1])

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self._stacked(query, batch)
            return nearer(
                [
                    grouped_cost_dtw(
                        version,
                        stacked.candidates,
                        terms,
                        self.window,
                        query_flags=query_flags,
                        candidate_flags=stacked.candidate_flags,
                        flag_weight=self.interaction_weights.carrier_status,
                    )
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``weighted_mean_bounds``)."""

        if not candidates:
            return self._empty(query)
        query_features, query_flags = self.frame_features_and_flags(query)
        versions = query_versions(query_features, self.mirror_columns)
        terms = self.cost_terms(query_features.shape[1])
        envelopes: list[VariableWeightEnvelope] = [
            variable_weight_envelope(version, terms, self.window, query_flags)
            for version in versions
        ]

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self._stacked(query, batch)
            return nearer(
                [
                    variable_weight_lower_bounds(
                        version,
                        stacked.candidates,
                        terms,
                        self.window,
                        query_flags=query_flags,
                        candidate_flags=stacked.candidate_flags,
                        flag_weight=self.interaction_weights.carrier_status,
                        envelope=envelope,
                    )
                    for version, envelope in zip(versions, envelopes, strict=True)
                ]
            )

        return in_chunks(chunk, candidates)

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(T, S + 4) per-frame features: the normalised shape features, then the
        interaction features (NaN where undefined), as ``distances_to`` stacks them."""

        return self.frame_features_and_flags(situation)[0]

    def frame_features_and_flags(
        self, situation: Situation
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """``frame_features`` and, per frame, whether a ball carrier is assigned."""

        r = self.representation(situation)
        return np.concatenate([r.shape, r.interaction], axis=1), r.assigned

    @property
    def flag_weight(self) -> float:
        """The weight of the carrier-status term (frames whose flags differ)."""

        return float(self.interaction_weights.carrier_status)

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The frame cost over ``frame_features``, which has S + 4 columns."""

        n_shape = features - len(INTERACTION_FEATURES)
        if n_shape != len(FEATURES):
            raise ValueError(
                f"expected {len(FEATURES) + len(INTERACTION_FEATURES)} feature columns, "
                f"got {features}"
            )
        return self._cost_terms(n_shape)

    def _cost_terms(self, n_shape: int) -> list[CostTerm]:
        """The frame cost's terms, in the order and with the arithmetic of frame_costs."""

        return [
            CostTerm(tuple(cols), getattr(self.shape_weights, group))
            for group, cols in SHAPE_GROUPS.items()
        ] + [
            CostTerm(tuple(n_shape + c for c in cols), w, "rms_if_defined")
            for group, cols in INTERACTION_GROUPS.items()
            if (w := getattr(self.interaction_weights, group)) != 0
        ]

    def _empty(self, query: Situation) -> NDArray[np.float64]:
        self.representation(query)
        return np.empty(0)

    def _stacked(self, query: Situation, candidates: Sequence[Situation]) -> _Stacked:
        """The query's and candidates' features and carrier flags, stacked for the kernels."""

        query_representation = self.representation(query)
        representations = []
        for candidate in candidates:
            representation = self.representation(candidate)
            if len(representation.shape) != len(query_representation.shape):
                raise ValueError(
                    "situations must have equal length, "
                    f"got {len(query_representation.shape)} and {len(representation.shape)}"
                )
            representations.append(representation)
        # Shape and interaction features side by side: columns [0, S) and [S, S + 4).
        return _Stacked(
            query=np.concatenate(
                [query_representation.shape, query_representation.interaction], axis=1
            ),
            candidates=np.stack(  # (n, S + 4, B)
                [np.concatenate([r.shape, r.interaction], axis=1) for r in representations],
                axis=-1,
            ),
            query_flags=query_representation.assigned,
            candidate_flags=np.stack([r.assigned for r in representations], axis=-1),
            n_shape=query_representation.shape.shape[1],
        )


@dataclass(frozen=True)
class _Stacked:
    query: NDArray[np.float64]  # (n, F)
    candidates: NDArray[np.float64]  # (n, F, B)
    query_flags: NDArray[np.bool_]  # (n,)
    candidate_flags: NDArray[np.bool_]  # (n, B)
    n_shape: int  # columns [0, n_shape) are shape features, the rest interaction
