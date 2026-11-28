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

Normalisation: local, physically motivated scales (``InteractionScales``)
------------------------------------------------------------------------
Each feature is divided by the range over which it is meaningful for the
ball carrier's local situation, not by the size of the pitch:

    pressure          ÷ 10 m    an opponent more than ~10 m away is not
                                pressing the carrier; ~2 s for a defender
                                at ~5 m/s to close.
    support_nearest,  ÷ 20 m    the range of a short, controlled pass;
    support_mean3               teammates beyond that are not immediate
                                support. One shared scale keeps the support
                                group's RMS meaningful in metres.
    closing_speed     ÷ 10 m/s  about one player's top sprint speed.

A first version used pitch-wide scales (125 m pitch diagonal and 20 m/s), which
measured these local quantities on a whole-pitch scale. A typical frame-pair
difference then came to about 0.03 for pressure and support, roughly 10x
smaller than ball (0.31) or centroids (0.18). With the local scales they
land at a similar size: pressure about 0.39, support about 0.22, closing
speed about 0.20 (medians over random frame pairs in the Metrica sample
games). That is a check on magnitudes; the scales were not fitted to the
data or chosen to produce particular neighbours.

Distance
--------
Frame cost is a weighted mean of per-group RMS differences, as in
multi_agent, over these groups:

    multi-agent:  ball, centroids, compactness, extent, defensive_line
    interaction:  pressure, support, closing_speed, carrier_status

Carrier availability acts as a **validity mask**. A group whose value is
undefined in either frame (unassigned frame, or the first k frames for closing
speed) is dropped from that frame pair's mean, and the remaining weights are
renormalised; nothing is set to zero:

    cost(i, j) = sum_g w_g m_g(i,j) rms_g(i,j) / sum_g w_g m_g(i,j)

where m_g(i,j) = 1 if group g is defined in both frames. The multi-agent
groups are always defined, so the denominator is never zero.

``carrier_status`` (1 for assigned frames, 0 otherwise; cost 1 when exactly
one of the two frames has a carrier) is an optional extra group with default
weight 0. The diagnostics showed that at weight 1 it outweighed every graded
interaction feature: it rewarded matching *when* a carrier exists rather than
*what* the carrier faces. It is kept for ablation.
One DTW alignment runs over this combined cost (Sakoe-Chiba band, default
10 frames, same as BallDTWDistance). Score = C / n, unitless.

A situation with no assigned frames is still comparable: its interaction
groups simply never contribute. (In the Metrica sample games every valid
situation has assigned frames at 2 m.)

Default weights: every group 1.0 except carrier_status 0.0. These are
provisional and untuned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import DEFAULT_WINDOW_FRAMES
from distance_similarity_functions.multi_agent import (
    AWAY,
    FEATURES,
    HOME,
    FeatureWeights,
    dtw_from_cost_matrix,
    normalize_features,
    observed_players,
    team_shape_features,
)
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

from .banded_dtw import CostTerm, grouped_cost_dtw, in_chunks
from .weighted_mean_bounds import (
    VariableWeightEnvelope,
    variable_weight_envelope,
    variable_weight_lower_bounds,
)

DEFAULT_MAX_CARRIER_DISTANCE_M = 2.0
DEFAULT_VELOCITY_LAG_FRAMES = 5  # 0.2 s at 25 Hz
SUPPORT_TEAMMATES = 3


# name -> group
INTERACTION_FEATURES: dict[str, str] = {
    "pressure": "pressure",
    "support_nearest": "support",
    "support_mean3": "support",
    "closing_speed": "closing_speed",
}
INTERACTION_FEATURE_NAMES = tuple(INTERACTION_FEATURES)


@dataclass(frozen=True)
class InteractionScales:
    """Normalisation divisors (see module docstring for the reasoning)."""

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
    carrier_status: float = 0.0  # optional; see module docstring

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

    home = observed_players(tracking.home_players, HOME)
    away = observed_players(tracking.away_players, AWAY)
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


def _group_columns(groups_in_order: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, group in enumerate(groups_in_order):
        groups.setdefault(group, []).append(i)
    return groups


SHAPE_GROUPS = _group_columns([group for _, group in FEATURES.values()])
INTERACTION_GROUPS = _group_columns(list(INTERACTION_FEATURES.values()))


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

    possessing_teams: Mapping[tuple[str, str], str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    shape_weights: FeatureWeights = field(default_factory=FeatureWeights)
    interaction_weights: InteractionWeights = InteractionWeights()
    scales: InteractionScales = InteractionScales()
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES
    cache: bool = False
    _memo: dict[tuple[str, str], _Representation] = field(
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
        return dtw_from_cost_matrix(self.frame_costs(ra, rb), self.window)

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]`` in batched passes (identical values)."""

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self._stacked(query, batch)
            return grouped_cost_dtw(
                stacked.query,
                stacked.candidates,
                self._cost_terms(stacked.n_shape),
                self.window,
                query_flags=stacked.query_flags,
                candidate_flags=stacked.candidate_flags,
                flag_weight=self.interaction_weights.carrier_status,
            )

        return in_chunks(chunk, candidates) if candidates else self._empty(query)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``weighted_mean_bounds``)."""

        envelope: list[VariableWeightEnvelope] = []

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = self._stacked(query, batch)
            terms = self._cost_terms(stacked.n_shape)
            if not envelope:  # depends only on the query: compute it once
                envelope.append(
                    variable_weight_envelope(stacked.query, terms, self.window, stacked.query_flags)
                )
            return variable_weight_lower_bounds(
                stacked.query,
                stacked.candidates,
                terms,
                self.window,
                query_flags=stacked.query_flags,
                candidate_flags=stacked.candidate_flags,
                flag_weight=self.interaction_weights.carrier_status,
                envelope=envelope[0],
            )

        return in_chunks(chunk, candidates) if candidates else self._empty(query)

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

        rq = self.representation(query)
        reps = []
        for candidate in candidates:
            rc = self.representation(candidate)
            if len(rc.shape) != len(rq.shape):
                raise ValueError(
                    f"situations must have equal length, got {len(rq.shape)} and {len(rc.shape)}"
                )
            reps.append(rc)
        # Shape and interaction features side by side: columns [0, S) and [S, S + 4).
        return _Stacked(
            query=np.concatenate([rq.shape, rq.interaction], axis=1),
            candidates=np.stack(  # (n, S + 4, B)
                [np.concatenate([r.shape, r.interaction], axis=1) for r in reps], axis=-1
            ),
            query_flags=rq.assigned,
            candidate_flags=np.stack([r.assigned for r in reps], axis=-1),
            n_shape=rq.shape.shape[1],
        )


@dataclass(frozen=True)
class _Stacked:
    query: NDArray[np.float64]  # (n, F)
    candidates: NDArray[np.float64]  # (n, F, B)
    query_flags: NDArray[np.bool_]  # (n,)
    candidate_flags: NDArray[np.bool_]  # (n, B)
    n_shape: int  # columns [0, n_shape) are shape features, the rest interaction
