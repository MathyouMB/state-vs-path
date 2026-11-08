"""Interaction-aware DTW distance: MultiAgentDistance features + local ball-carrier interactions.

Inputs are the same as ``MultiAgentDistance``: situations already normalised to the
canonical attacking direction (possessing team attacks +x) and an external
``possessing_teams`` lookup ``(match_id, situation_id) -> "Home" | "Away"``. The
same tracking-completeness rules apply (they are enforced by
``team_shape_features``). Only frames inside the situation's own window are used.

Ball carrier (provisional heuristic)
------------------------------------
In each frame the carrier is the possessing-team player (goalkeeper included)
nearest the ball, *if* that player is within ``max_carrier_distance`` metres
(default 2.0 m). Otherwise the frame is **unassigned**: no one is confidently
on the ball (typically a pass or a loose ball). Unassigned frames get no
interaction values (NaN); nothing is filled in.

Interaction features per frame (raw units; NaN where undefined)
---------------------------------------------------------------
    pressure          m    distance from carrier to nearest opponent (any
                           opponent, goalkeeper included)
    support_nearest   m    distance from carrier to nearest teammate
    support_mean3     m    mean distance from carrier to its 3 nearest teammates
    closing_speed     m/s  rate at which the nearest opponent (at frame t)
                           closes on the carrier (at frame t):
                               -(d_t - d_{t-k}) / (time_t - time_{t-k})
                           where d is the distance between those *same two
                           players* at each time and k = velocity_lag_frames
                           (default 5 = 0.2 s at 25 Hz). Positive = approaching,
                           negative = retreating. Backward difference only
                           (causal); undefined for the first k frames.

All four are distances between players, so they don't depend on player order
or on pitch orientation.

Normalisation (same principle as multi_agent: divide by the plausible range)
------------------------------------------------------------------------------
Distances ÷ 125 m (pitch diagonal, the largest possible player-player
distance); closing speed ÷ 20 m/s (two players sprinting at ~10 m/s straight
toward each other).

Distance
--------
Frame cost is a weighted mean of per-group RMS differences, as in
multi_agent, over these groups:

    multi-agent:  ball, centroids, compactness, extent, defensive_line
    interaction:  pressure, support, closing_speed, carrier_status

``carrier_status`` is 1 for assigned frames and 0 for unassigned ones, so its
cost is 1 when exactly one of the two frames has a carrier, else 0. A group
whose value is undefined in either frame (unassigned frame, or the first k
frames for closing speed) is dropped from that frame pair's mean, and the
remaining weights are renormalised:

    cost(i, j) = sum_g w_g m_g(i,j) rms_g(i,j) / sum_g w_g m_g(i,j)

where m_g(i,j) = 1 if group g is defined in both frames. The multi-agent and
carrier_status groups are always defined, so the denominator is never zero.
One DTW alignment runs over this combined cost (Sakoe-Chiba band, default
10 frames, same as BallDTWDistance). Score = C / n, unitless.

A situation with no assigned frames is still comparable: its interaction
groups simply never contribute, apart from carrier_status. (In the Metrica
sample games every valid situation has assigned frames at 2 m.)

Default weights: every group 1.0. These are provisional and untuned.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import DEFAULT_WINDOW_FRAMES
from distance_similarity_functions.multi_agent import (
    AWAY,
    FEATURES,
    HOME,
    FeatureWeights,
    _dtw,
    _observed_players,
    normalize_features,
    team_shape_features,
)
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

DEFAULT_MAX_CARRIER_DISTANCE_M = 2.0
DEFAULT_VELOCITY_LAG_FRAMES = 5  # 0.2 s at 25 Hz
SUPPORT_TEAMMATES = 3

PITCH_DIAGONAL_M = float(np.hypot(105.0, 68.0))
MAX_RELATIVE_SPEED_MS = 20.0

# name -> (normalisation scale, group)
INTERACTION_FEATURES: dict[str, tuple[float, str]] = {
    "pressure": (PITCH_DIAGONAL_M, "pressure"),
    "support_nearest": (PITCH_DIAGONAL_M, "support"),
    "support_mean3": (PITCH_DIAGONAL_M, "support"),
    "closing_speed": (MAX_RELATIVE_SPEED_MS, "closing_speed"),
}
INTERACTION_FEATURE_NAMES = tuple(INTERACTION_FEATURES)
INTERACTION_SCALES = np.array([scale for scale, _ in INTERACTION_FEATURES.values()])


@dataclass(frozen=True)
class InteractionWeights:
    """Per-group weights for the interaction groups. Provisional and untuned."""

    pressure: float = 1.0
    support: float = 1.0
    closing_speed: float = 1.0
    carrier_status: float = 1.0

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


# --- feature extraction --------------------------------------------------------------------


def interaction_features(
    tracking: TrackingSequence,
    possessing_team: str,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
) -> InteractionFeatures:
    """Per-frame interaction features (see module docstring). Raises like team_shape_features."""

    if not (np.isfinite(max_carrier_distance) and max_carrier_distance > 0):
        raise ValueError(f"max_carrier_distance must be > 0, got {max_carrier_distance!r}")
    if isinstance(velocity_lag_frames, bool) or not isinstance(velocity_lag_frames, int):
        raise ValueError(f"velocity_lag_frames must be an integer, got {velocity_lag_frames!r}")
    if velocity_lag_frames < 1:
        raise ValueError(f"velocity_lag_frames must be >= 1, got {velocity_lag_frames!r}")
    team_shape_features(tracking, possessing_team)  # shared validation (ball, completeness)

    home = _observed_players(tracking.home_players, HOME)
    away = _observed_players(tracking.away_players, AWAY)
    attackers, defenders = (home, away) if possessing_team == HOME else (away, home)
    ball = np.asarray(tracking.ball, dtype=np.float64)[:, :2]
    times = np.asarray(tracking.timestamps, dtype=np.float64)
    n = len(ball)

    to_ball = np.linalg.norm(attackers - ball[:, None], axis=-1)  # (T, A)
    nearest = to_ball.argmin(axis=1)
    carrier_distance = to_ball[np.arange(n), nearest]
    carrier = np.where(carrier_distance <= max_carrier_distance, nearest, -1)

    values = np.full((n, len(INTERACTION_FEATURE_NAMES)), np.nan)
    for t in np.flatnonzero(carrier >= 0):
        c = carrier[t]
        here = attackers[t, c]
        opp = np.linalg.norm(defenders[t] - here, axis=-1)
        mates = np.sort(np.linalg.norm(np.delete(attackers[t], c, axis=0) - here, axis=-1))
        nearest_opp = int(opp.argmin())
        values[t, 0] = opp[nearest_opp]
        values[t, 1] = mates[0]
        values[t, 2] = mates[:SUPPORT_TEAMMATES].mean()

        s = t - velocity_lag_frames
        if s >= 0:
            dt = times[t] - times[s]
            if not dt > 0:
                raise ValueError(f"timestamps must increase, got {times[s]} then {times[t]}")
            before = np.linalg.norm(defenders[s, nearest_opp] - attackers[s, c])
            values[t, 3] = -(opp[nearest_opp] - before) / dt
    return InteractionFeatures(values, carrier.astype(np.int64), carrier_distance)


# --- distance -------------------------------------------------------------------------------


def _group_columns(features: Mapping[str, tuple[float, str]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, (_, group) in enumerate(features.values()):
        groups.setdefault(group, []).append(i)
    return groups


SHAPE_GROUPS = _group_columns(FEATURES)
INTERACTION_GROUPS = _group_columns(INTERACTION_FEATURES)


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
    """

    possessing_teams: Mapping[tuple[str, str], str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    shape_weights: FeatureWeights = field(default_factory=FeatureWeights)
    interaction_weights: InteractionWeights = InteractionWeights()
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES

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
        team = self._team(situation)
        inter = self.features(situation)
        return _Representation(
            shape=normalize_features(team_shape_features(situation.tracking, team)),
            interaction=inter.values / INTERACTION_SCALES,
            assigned=inter.assigned,
        )

    def frame_costs(self, a: _Representation, b: _Representation) -> NDArray[np.float64]:
        """(n, n) combined per-frame-pair cost (see module docstring)."""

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

    def __call__(self, a: Situation, b: Situation) -> float:
        ra, rb = self.representation(a), self.representation(b)
        if len(ra.shape) != len(rb.shape):
            raise ValueError(
                f"situations must have equal length, got {len(ra.shape)} and {len(rb.shape)}"
            )
        return _dtw(self.frame_costs(ra, rb), self.window)
