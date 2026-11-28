"""Multi-agent DTW distance: ball trajectory + team shape under one temporal alignment.

Input requirements
------------------
Canonical attacking direction (required, not checked): every situation must
already be normalised with ``pitch_orientation.normalize_window`` so that the
team in possession attacks toward +x, in centre-origin metres. Goalkeepers,
the defensive line and all positional features are defined relative to that
direction; raw (unoriented) coordinates give wrong goalkeepers and misleading
distances without raising an error, because ``Situation`` does not record
whether it has been oriented.

Possession: ``Situation`` does not record which team has the ball, so the
possessing team ("Home" or "Away") is supplied per situation through
``possessing_teams``, keyed by ``(match_id, situation_id)``. That team attacks;
the other defends. Home/away labels are never used to decide roles.

Per-frame features (all in metres, in the canonical frame)
------------------------------------------------------------
Goalkeepers: per team, the player with the most extreme mean x over the
situation toward its own goal (attackers: lowest x; defenders: highest x).
Every other observed player counts as outfield. Every feature is computed from
a team's set of positions, so player order and slot identity don't matter.

    ball_x, ball_y              ball position
    att_centroid_x/y            mean position of attacking outfield players
    def_centroid_x/y            mean position of defending outfield players
    att/def_compactness         mean distance of outfield players from their centroid
    att/def_width               outfield y-range (max y - min y)
    att/def_depth               outfield x-range (max x - min x)
    def_deepest_outfield_x      x of the defending outfield player nearest the
                                defenders' goal (+x): a simple proxy for how
                                high the back line sits (smaller x = higher).
                                Not the offside line, which is set by the
                                second-last defender counting the goalkeeper
                                and is also bounded by the ball and halfway line.

Normalisation
-------------
Fixed min-max scales taken from pitch geometry, not fitted to data: x-like
features ÷ 105 m (pitch length), y-like features ÷ 68 m (pitch width), and
compactness ÷ 62.6 m (half the pitch diagonal, its geometric upper bound).
Each feature then spans roughly [-0.5, 0.5] or [0, 1].

Distance
--------
The features fall into groups (ball, centroids, compactness, extent = width and
depth, defensive line). For frames i of a and j of b, a group's cost is the RMS
difference of its normalised features. The frame cost is the weighted mean of
the group costs:

    cost(i, j) = sum_g w_g * rms_g(i, j) / sum_g w_g

DTW runs once over this combined cost (one shared alignment for every group),
with the same Sakoe-Chiba band as BallDTWDistance (default 10 frames). The
score is C / n, the mean normalised cost per frame (unitless, 0 = identical).

Minimum tracking completeness (otherwise an error is raised; nothing is interpolated)
-------------------------------------------------------------------------------------
- The ball is observed in every frame.
- Each player slot is observed in every frame of the situation or in none of
  them (a slot seen in only some frames is rejected, e.g. mid-window dropout).
- Each team has at least MIN_PLAYERS_PER_TEAM fully observed players, i.e. a
  goalkeeper plus at least MIN_PLAYERS_PER_TEAM - 1 outfield players (the Laws
  of the Game minimum).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import (
    DEFAULT_WINDOW_FRAMES,
    MissingBallObservationError,
)
from soccer_situation_domain.match import AWAY, HOME
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

from .banded_dtw import CostTerm, grouped_cost_dtw, in_chunks
from .lower_bounds import grouped_cost_lower_bounds, query_envelope

MIN_PLAYERS_PER_TEAM = 7

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
HALF_DIAGONAL_M = float(np.hypot(PITCH_LENGTH_M, PITCH_WIDTH_M) / 2)

# name -> (normalisation scale, group)
FEATURES: dict[str, tuple[float, str]] = {
    "ball_x": (PITCH_LENGTH_M, "ball"),
    "ball_y": (PITCH_WIDTH_M, "ball"),
    "att_centroid_x": (PITCH_LENGTH_M, "centroids"),
    "att_centroid_y": (PITCH_WIDTH_M, "centroids"),
    "def_centroid_x": (PITCH_LENGTH_M, "centroids"),
    "def_centroid_y": (PITCH_WIDTH_M, "centroids"),
    "att_compactness": (HALF_DIAGONAL_M, "compactness"),
    "def_compactness": (HALF_DIAGONAL_M, "compactness"),
    "att_width": (PITCH_WIDTH_M, "extent"),
    "def_width": (PITCH_WIDTH_M, "extent"),
    "att_depth": (PITCH_LENGTH_M, "extent"),
    "def_depth": (PITCH_LENGTH_M, "extent"),
    "def_deepest_outfield_x": (PITCH_LENGTH_M, "defensive_line"),
}
FEATURE_NAMES = tuple(FEATURES)
FEATURE_SCALES = np.array([scale for scale, _ in FEATURES.values()])


class MissingPlayerObservationError(ValueError):
    """Player tracking is below the minimum completeness documented above."""


@dataclass(frozen=True)
class FeatureWeights:
    """Per-group weights. Provisional and untuned: every group counts equally."""

    ball: float = 1.0
    centroids: float = 1.0
    compactness: float = 1.0
    extent: float = 1.0
    defensive_line: float = 1.0

    def __post_init__(self) -> None:
        values = [getattr(self, f.name) for f in fields(self)]
        if any(not np.isfinite(v) or v < 0 for v in values) or sum(values) == 0:
            raise ValueError(f"weights must be finite, >= 0 and not all zero: {self}")


# --- representation ---------------------------------------------------------------------


def observed_players(players: NDArray[np.float64], team: str) -> NDArray[np.float64]:
    """(T, P_on, 2): the slots observed in every frame; rejects partly observed slots."""

    xy = np.asarray(players, dtype=np.float64)[..., :2]
    observed = ~np.isnan(xy).any(axis=-1)  # (T, P)
    full, never = observed.all(axis=0), ~observed.any(axis=0)
    if not (full | never).all():
        raise MissingPlayerObservationError(
            f"{team}: {int((~(full | never)).sum())} player slot(s) observed in only some frames"
        )
    if full.sum() < MIN_PLAYERS_PER_TEAM:
        raise MissingPlayerObservationError(
            f"{team}: {int(full.sum())} observed players, need >= {MIN_PLAYERS_PER_TEAM}"
        )
    return xy[:, full]


def _outfield(players: NDArray[np.float64], keeper_at_max_x: bool) -> NDArray[np.float64]:
    mean_x = players[..., 0].mean(axis=0)
    keeper = int(np.argmax(mean_x) if keeper_at_max_x else np.argmin(mean_x))
    return np.delete(players, keeper, axis=1)


def _shape(outfield: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    centroid = outfield.mean(axis=1)  # (T, 2)
    compactness = np.linalg.norm(outfield - centroid[:, None], axis=-1).mean(axis=1)
    width = np.ptp(outfield[..., 1], axis=1)
    depth = np.ptp(outfield[..., 0], axis=1)
    return centroid, compactness, width, depth


def team_shape_features(tracking: TrackingSequence, possessing_team: str) -> NDArray[np.float64]:
    """(T, len(FEATURE_NAMES)) raw features in metres.

    `tracking` must be in canonical coordinates (possessing team attacks +x).
    """

    if possessing_team not in (HOME, AWAY):
        raise ValueError(f"possessing_team must be {HOME!r} or {AWAY!r}, got {possessing_team!r}")
    ball = np.asarray(tracking.ball, dtype=np.float64)
    if ball.ndim != 2 or ball.shape[1] < 2 or len(ball) == 0:
        raise ValueError(f"expected non-empty (T, 2+) ball positions, got {ball.shape}")
    ball = ball[:, :2]
    if np.isnan(ball).any():
        raise MissingBallObservationError(
            f"{int(np.isnan(ball).any(axis=1).sum())} frame(s) have missing ball positions"
        )

    home = observed_players(tracking.home_players, HOME)
    away = observed_players(tracking.away_players, AWAY)
    attackers, defenders = (home, away) if possessing_team == HOME else (away, home)
    att = _outfield(attackers, keeper_at_max_x=False)  # attackers defend the -x goal
    defs = _outfield(defenders, keeper_at_max_x=True)  # defenders defend the +x goal

    (att_c, att_comp, att_w, att_d), (def_c, def_comp, def_w, def_d) = _shape(att), _shape(defs)
    features = np.column_stack(
        [
            ball,
            att_c,
            def_c,
            att_comp,
            def_comp,
            att_w,
            def_w,
            att_d,
            def_d,
            defs[..., 0].max(axis=1),
        ]
    )
    if not np.isfinite(features).all():
        raise ValueError("tracking contains infinite values")
    return features


def normalize_features(features: NDArray[np.float64]) -> NDArray[np.float64]:
    normalized: NDArray[np.float64] = features / FEATURE_SCALES
    return normalized


# --- distance -------------------------------------------------------------------------------


def _frame_costs(
    a: NDArray[np.float64], b: NDArray[np.float64], weights: FeatureWeights
) -> NDArray[np.float64]:
    """(n, n) weighted mean over groups of per-group RMS differences."""

    groups = [g for _, g in FEATURES.values()]
    total = np.zeros((len(a), len(b)))
    weight_sum = 0.0
    for name in dict.fromkeys(groups):
        w = getattr(weights, name)
        if w == 0:
            continue
        cols = [i for i, g in enumerate(groups) if g == name]
        diff = a[:, None, cols] - b[None, :, cols]
        total += w * np.sqrt((diff**2).mean(axis=-1))
        weight_sum += w
    return total / weight_sum


def dtw_from_cost_matrix(cost: NDArray[np.float64], window: int) -> float:
    """Banded DTW over a precomputed (n, n) frame-cost matrix: total cost divided by n."""

    n = len(cost)
    acc = np.full((n + 1, n + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(n, i + window) + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, n] / n)


@dataclass(frozen=True)
class MultiAgentDistance:
    """DistanceFunction: DTW over ball + team-shape features (see module docstring).

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``(situation.match_id, situation.id)`` to the team in
    possession, "Home" or "Away".
    """

    possessing_teams: Mapping[tuple[str, str], str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    weights: FeatureWeights = FeatureWeights()
    cache: bool = False
    _memo: dict[tuple[str, str], NDArray[np.float64]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 0:
            raise ValueError(f"window must be a non-negative integer, got {self.window!r}")

    def features(self, situation: Situation) -> NDArray[np.float64]:
        """Normalised (T, F) representation used for the distance.

        With ``cache=True`` it is computed once per ``(match_id, situation id)`` key; only
        use that when the key identifies one fixed situation (as in an evaluation run).
        """

        key = (situation.match_id, situation.id)
        if key not in self.possessing_teams:
            raise KeyError(f"no possessing team for situation {key}")
        if self.cache and key in self._memo:
            return self._memo[key]
        raw = team_shape_features(situation.tracking, self.possessing_teams[key])
        normalized = normalize_features(raw)
        if self.cache:
            self._memo[key] = normalized
        return normalized

    def __call__(self, a: Situation, b: Situation) -> float:
        fa, fb = self.features(a), self.features(b)
        if len(fa) != len(fb):
            raise ValueError(f"situations must have equal length, got {len(fa)} and {len(fb)}")
        return dtw_from_cost_matrix(_frame_costs(fa, fb, self.weights), self.window)

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]`` in batched passes (identical values)."""

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            fq, fs = self._stacked(query, batch)
            return grouped_cost_dtw(fq, fs, self._cost_terms(), self.window)

        return in_chunks(chunk, candidates) if candidates else self._empty(query)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``lower_bounds``)."""

        envelope: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            fq, fs = self._stacked(query, batch)
            if not envelope:  # depends only on the query: compute it once
                envelope.append(query_envelope(fq, self.window))
            return grouped_cost_lower_bounds(fq, fs, self._cost_terms(), self.window, envelope[0])

        return in_chunks(chunk, candidates) if candidates else self._empty(query)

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

        groups = [g for _, g in FEATURES.values()]
        return [
            CostTerm(tuple(i for i, g in enumerate(groups) if g == name), w)
            for name in dict.fromkeys(groups)
            if (w := getattr(self.weights, name)) != 0
        ]

    def _empty(self, query: Situation) -> NDArray[np.float64]:
        self.features(query)
        return np.empty(0)

    def _stacked(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The query's features (n, F) and the candidates' stacked as (n, F, B)."""

        fq = self.features(query)
        stacked = []
        for candidate in candidates:
            fc = self.features(candidate)
            if len(fc) != len(fq):
                raise ValueError(f"situations must have equal length, got {len(fq)} and {len(fc)}")
            stacked.append(fc)
        return fq, np.stack(stacked, axis=-1)
