"""End-state distance: how alike two situations are in their last moments (0.2 s by default).

Each situation is summarised by one vector: where the ball and the two teams are, how they
are moving and what the ball carrier faces, averaged over the last ``state_frames`` frames of
its window. Each feature is divided by its spread over the corpus, and the distance is the
Euclidean distance between the two vectors. It is computed by the DTW engine as a single
frame with no warping band (``GroupedCostDistance``), so the feature index and the speed
benchmark use it like the DTW distances. Situations must already be oriented so the team
in possession attacks +x, and the possessing team is given per situation through
``possessing_teams``, as for ``MultiAgentDistance``. Missing ball or player observations
raise, as they do there. The distance is mirror-invariant by default (``mirror``, D29).

Features, scales and why the end of the window: ``docs/methods/end_state.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from soccer_situation_domain import (
    FRAME_SECONDS,
    GOAL_WIDTH_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    Situation,
    SituationKey,
    TrackingSequence,
    situation_key,
)

from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .interaction import (
    CLOSING_SPEED,
    DEFAULT_VELOCITY_LAG_FRAMES,
    PRESSURE,
    SUPPORT_MEAN3,
    SUPPORT_NEAREST,
    interaction_features,
)
from .mirror import nearer, query_versions
from .multi_agent import FEATURE_NAMES as SHAPE_FEATURE_NAMES
from .multi_agent import observed_teams, possessing_team, team_shape_features

STATE_FRAMES = round(0.2 / FRAME_SECONDS)
VELOCITY_LAG_FRAMES = DEFAULT_VELOCITY_LAG_FRAMES


def min_frames(state_frames: int) -> int:
    """The fewest frames with an end state: those it averages, and the lag of the first one's
    velocity."""

    return state_frames + VELOCITY_LAG_FRAMES


MIN_FRAMES = min_frames(STATE_FRAMES)

GOAL_X_M = PITCH_LENGTH_M / 2
GOAL_POST_Y_M = GOAL_WIDTH_M / 2
TOUCHLINE_Y_M = PITCH_WIDTH_M / 2
CLOSE_DEFENDER_M = 5.0
NEAR_PLAYER_M = 10.0

# name -> scale: the feature's standard deviation over the evaluation corpus's situations
# (all 83 matches, D36; no outcome labels), to two significant figures (``fit_scales``).
FEATURES: dict[str, float] = {
    "ball_x": 23.0,
    "ball_y": 19.0,
    "ball_velocity_x": 5.5,
    "ball_velocity_y": 6.3,
    "ball_speed": 5.1,
    "goal_distance": 21.0,
    "goal_angle": 0.28,
    "touchline_distance": 9.7,
    "att_centroid_x": 17.0,
    "att_centroid_y": 8.4,
    "def_centroid_x": 17.0,
    "def_centroid_y": 8.5,
    "att_compactness": 2.9,
    "def_compactness": 2.4,
    "att_width": 9.2,
    "def_width": 6.0,
    "att_depth": 6.3,
    "def_depth": 7.6,
    "def_deepest_outfield_x": 14.0,
    "att_most_advanced_x": 15.0,
    "att_centroid_velocity_x": 1.7,
    "att_centroid_velocity_y": 1.2,
    "def_centroid_velocity_x": 1.9,
    "def_centroid_velocity_y": 1.4,
    "nearest_defender_distance": 5.6,
    "nearest_attacker_distance": 4.1,
    "defenders_within_5m": 0.72,
    "defenders_within_10m": 1.4,
    "attackers_within_10m": 0.98,
    "defenders_goal_side": 2.8,
    "attackers_ahead_of_ball": 3.0,
    "defenders_in_shooting_cone": 0.82,
    "pressure": 5.1,
    "support_nearest": 4.3,
    "support_mean3": 4.3,
    "closing_speed": 1.9,
    "carrier_assigned": 0.48,
}
FEATURE_NAMES = tuple(FEATURES)
FEATURE_SCALES = np.array(list(FEATURES.values()))
# The features a left-right reflection negates: the y coordinates and y velocities.
MIRROR_COLUMNS = tuple(column for column, name in enumerate(FEATURE_NAMES) if name.endswith("_y"))

# The multi-agent features used as they are, at each of the last frames.
TEAM_SHAPE_NAMES = (
    "att_centroid_x",
    "att_centroid_y",
    "def_centroid_x",
    "def_centroid_y",
    "att_compactness",
    "def_compactness",
    "att_width",
    "def_width",
    "att_depth",
    "def_depth",
    "def_deepest_outfield_x",
)
CENTROID_NAMES = ("att_centroid_x", "att_centroid_y", "def_centroid_x", "def_centroid_y")

# The interaction features, by their column in ``InteractionFeatures.values``. They are
# undefined in a frame with no ball carrier; if no carrier is assigned in any of the last
# frames, each takes its mean over the corpus (``UNDEFINED_VALUES``), and
# ``carrier_assigned`` (0) records that no one was on the ball.
CARRIER_COLUMNS = {
    "pressure": PRESSURE,
    "support_nearest": SUPPORT_NEAREST,
    "support_mean3": SUPPORT_MEAN3,
    "closing_speed": CLOSING_SPEED,
}
UNDEFINED_VALUES: dict[str, float] = {
    "pressure": 7.5,
    "support_nearest": 10.0,
    "support_mean3": 14.0,
    "closing_speed": 1.1,
}


def backward_velocity(
    positions: NDArray[np.float64], times: NDArray[np.float64], lag: int
) -> NDArray[np.float64]:
    """(T - lag, ...) velocity at frames lag..T-1, from each frame and the one ``lag`` before."""

    elapsed = times[lag:] - times[:-lag]
    if not (elapsed > 0).all():
        raise ValueError("timestamps must increase")

    per_frame = elapsed.reshape((len(elapsed),) + (1,) * (positions.ndim - 1))
    velocity: NDArray[np.float64] = (positions[lag:] - positions[:-lag]) / per_frame
    return velocity


def in_shooting_cone(players: NDArray[np.float64], ball: NDArray[np.float64]) -> NDArray[np.bool_]:
    """(T, P) whether each player is inside the angle between the goalposts, seen from the ball."""

    to_player = players - ball[:, None]
    to_left_post = (np.array([GOAL_X_M, GOAL_POST_Y_M]) - ball)[:, None]
    to_right_post = (np.array([GOAL_X_M, -GOAL_POST_Y_M]) - ball)[:, None]

    right_of_left_post = (
        to_left_post[..., 0] * to_player[..., 1] - to_left_post[..., 1] * to_player[..., 0]
    )
    left_of_right_post = (
        to_player[..., 0] * to_right_post[..., 1] - to_player[..., 1] * to_right_post[..., 0]
    )

    inside: NDArray[np.bool_] = (right_of_left_post <= 0) & (left_of_right_post <= 0)
    return inside


def _per_frame_values(
    tracking: TrackingSequence, possessing_team: str, state_frames: int
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    """Every frame's values of the features that are averaged as they are, by name (the
    velocities NaN before ``VELOCITY_LAG_FRAMES``), and the (T, len(CARRIER_COLUMNS))
    carrier features (NaN in frames without a carrier)."""

    times = np.asarray(tracking.timestamps, dtype=np.float64)
    if len(times) < min_frames(state_frames):
        raise ValueError(f"need at least {min_frames(state_frames)} frames, got {len(times)}")

    shape = team_shape_features(tracking, possessing_team)  # validates ball and players
    carrier = interaction_features(tracking, possessing_team)
    attackers, defenders = observed_teams(tracking, possessing_team)
    ball = np.asarray(tracking.ball, dtype=np.float64)[:, :2]

    centroids = shape[:, [SHAPE_FEATURE_NAMES.index(name) for name in CENTROID_NAMES]]
    velocities = np.full((len(times), 2 + len(CENTROID_NAMES)), np.nan)
    velocities[VELOCITY_LAG_FRAMES:] = backward_velocity(
        np.column_stack([ball, centroids]), times, VELOCITY_LAG_FRAMES
    )
    ball_velocity, att_velocity, def_velocity = np.split(velocities, 3, axis=1)

    defender_distances = np.linalg.norm(defenders - ball[:, None], axis=-1)
    attacker_distances = np.linalg.norm(attackers - ball[:, None], axis=-1)

    per_frame = {
        "ball_x": ball[:, 0],
        "ball_y": ball[:, 1],
        "ball_velocity_x": ball_velocity[:, 0],
        "ball_velocity_y": ball_velocity[:, 1],
        "ball_speed": np.linalg.norm(ball_velocity, axis=1),
        "goal_distance": np.hypot(GOAL_X_M - ball[:, 0], ball[:, 1]),
        "goal_angle": np.abs(np.arctan2(ball[:, 1], GOAL_X_M - ball[:, 0])),
        "touchline_distance": TOUCHLINE_Y_M - np.abs(ball[:, 1]),
        **{name: shape[:, SHAPE_FEATURE_NAMES.index(name)] for name in TEAM_SHAPE_NAMES},
        "att_most_advanced_x": attackers[..., 0].max(axis=1),
        "att_centroid_velocity_x": att_velocity[:, 0],
        "att_centroid_velocity_y": att_velocity[:, 1],
        "def_centroid_velocity_x": def_velocity[:, 0],
        "def_centroid_velocity_y": def_velocity[:, 1],
        "nearest_defender_distance": defender_distances.min(axis=1),
        "nearest_attacker_distance": attacker_distances.min(axis=1),
        "defenders_within_5m": (defender_distances < CLOSE_DEFENDER_M).sum(axis=1),
        "defenders_within_10m": (defender_distances < NEAR_PLAYER_M).sum(axis=1),
        "attackers_within_10m": (attacker_distances < NEAR_PLAYER_M).sum(axis=1),
        "defenders_goal_side": (defenders[..., 0] > ball[:, None, 0]).sum(axis=1),
        "attackers_ahead_of_ball": (attackers[..., 0] > ball[:, None, 0]).sum(axis=1),
        "defenders_in_shooting_cone": in_shooting_cone(defenders, ball).sum(axis=1),
        "carrier_assigned": carrier.assigned,
    }

    carrier_values = carrier.values[:, list(CARRIER_COLUMNS.values())]
    return {name: np.asarray(values, np.float64) for name, values in per_frame.items()}, (
        carrier_values
    )


def _mean_where_defined(values: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    """The mean of the defined (not NaN) values along ``axis``; NaN where none is defined."""

    defined = ~np.isnan(values)
    counts = defined.sum(axis=axis)
    totals = np.where(defined, values, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        means: NDArray[np.float64] = totals / counts

    return means


def end_state_features(
    tracking: TrackingSequence, possessing_team: str, state_frames: int = STATE_FRAMES
) -> NDArray[np.float64]:
    """(len(FEATURE_NAMES),) raw end-state features, in metres, m/s, radians and counts.

    `tracking` must be in canonical coordinates (possessing team attacks +x). The carrier
    features are NaN if no carrier is assigned in any of the last ``state_frames`` frames.
    Raises like ``team_shape_features``.
    """

    last: NDArray[np.float64] = end_state_trajectory(tracking, possessing_team, state_frames)[-1]
    return last


def end_state_trajectory(
    tracking: TrackingSequence, possessing_team: str, state_frames: int = STATE_FRAMES
) -> NDArray[np.float64]:
    """(T, len(FEATURE_NAMES)): row t is the raw end state of the situation's first t + 1
    frames, NaN for the first ``min_frames(state_frames) - 1`` rows, which are too short to have one.

    `tracking` must be in canonical coordinates (possessing team attacks +x). Raises like
    ``end_state_features``.
    """

    per_frame, carrier_values = _per_frame_values(tracking, possessing_team, state_frames)
    plain = np.column_stack(list(per_frame.values()))

    # (windows, features, state_frames): the frames each end state averages
    plain_windows = sliding_window_view(plain, state_frames, axis=0)
    carrier_windows = sliding_window_view(carrier_values, state_frames, axis=0)
    summary = dict(zip(per_frame, plain_windows.mean(axis=-1).T, strict=True))
    summary |= dict(zip(CARRIER_COLUMNS, _mean_where_defined(carrier_windows, -1).T, strict=True))

    trajectory = np.full((len(plain), len(FEATURE_NAMES)), np.nan)
    first = min_frames(state_frames) - 1
    windows_before_first = first - (state_frames - 1)
    trajectory[first:] = np.column_stack(
        [summary[name][windows_before_first:] for name in FEATURE_NAMES]
    )
    return trajectory


@dataclass(frozen=True)
class EndStateScaling:
    """How raw end-state features are made comparable: each feature's scale, in
    ``FEATURE_NAMES`` order, and the value an undefined carrier feature takes."""

    scales: tuple[float, ...]
    undefined_values: Mapping[str, float]

    def __post_init__(self) -> None:
        if len(self.scales) != len(FEATURE_NAMES):
            raise ValueError(f"need {len(FEATURE_NAMES)} scales, got {len(self.scales)}")

        flat = [name for name, scale in zip(FEATURE_NAMES, self.scales, strict=True) if scale <= 0]
        if flat:
            raise ValueError(f"every scale must be positive; {flat} are not (no spread?)")
        if set(self.undefined_values) != set(UNDEFINED_VALUES):
            raise ValueError(f"need undefined values for exactly {list(UNDEFINED_VALUES)}")

    def parameters(self) -> dict[str, float]:
        """Every scale and undefined value by name, such as ``scale:ball_x`` and
        ``undefined:pressure``."""

        return {
            **{
                f"scale:{name}": scale
                for name, scale in zip(FEATURE_NAMES, self.scales, strict=True)
            },
            **{f"undefined:{name}": value for name, value in self.undefined_values.items()},
        }


# The scaling fitted on the evaluation corpus, which ``end_state`` uses.
CORPUS_SCALING = EndStateScaling(tuple(FEATURES.values()), UNDEFINED_VALUES)


def normalize_state(
    features: NDArray[np.float64], scaling: EndStateScaling = CORPUS_SCALING
) -> NDArray[np.float64]:
    """Raw end-state features (one state, or one per row), undefined carrier features
    filled in, divided by the scales."""

    filled = features.copy()
    for name, value in scaling.undefined_values.items():
        column = filled[..., FEATURE_NAMES.index(name)]
        column[np.isnan(column)] = value

    normalized: NDArray[np.float64] = filled / np.array(scaling.scales)
    return normalized


def fit_scaling(raw_states: NDArray[np.float64]) -> EndStateScaling:
    """The ``EndStateScaling`` of raw end states, one per row (``fit_scales``)."""

    scales, undefined_values = fit_scales(raw_states)
    return EndStateScaling(tuple(scales.values()), undefined_values)


def fit_scales(raw_states: NDArray[np.float64]) -> tuple[dict[str, float], dict[str, float]]:
    """``FEATURES``' scales and ``UNDEFINED_VALUES`` fitted to raw end states, one per row.

    A scale is the feature's standard deviation over the rows where it is defined, and an
    undefined value is the carrier feature's mean over them, both to two significant figures.
    """

    spreads = np.nanstd(raw_states, axis=0)
    means = np.nanmean(raw_states, axis=0)

    scales = {
        name: _two_significant_figures(spread)
        for name, spread in zip(FEATURE_NAMES, spreads, strict=True)
    }
    undefined_values = {
        name: _two_significant_figures(means[FEATURE_NAMES.index(name)])
        for name in UNDEFINED_VALUES
    }

    return scales, undefined_values


def _two_significant_figures(value: float) -> float:
    return float(f"{value:.2g}")


@dataclass(frozen=True)
class EndStateDistance:
    """DistanceFunction: Euclidean distance between two situations' end states.

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``situation_key(situation)`` to the team in
    possession, "Home" or "Away". ``state_frames`` is how many of the last frames are averaged.
    ``scaling`` makes the features comparable, and ``raw_states``, if given, holds every
    situation's raw ``end_state_features`` already computed, by key.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    state_frames: int = STATE_FRAMES
    cache: bool = False
    mirror_invariant: bool = True
    scaling: EndStateScaling = CORPUS_SCALING
    raw_states: Mapping[SituationKey, NDArray[np.float64]] | None = field(default=None, repr=False)
    _memo: dict[SituationKey, NDArray[np.float64]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.state_frames < 1:
            raise ValueError(f"state_frames must be >= 1, got {self.state_frames}")

    def state(self, situation: Situation) -> NDArray[np.float64]:
        """The normalised (len(FEATURE_NAMES),) end state the distance compares.

        With ``cache=True`` it is computed once per ``(match_id, situation id)`` key; only
        use that when the key identifies one fixed situation (as in an evaluation run).
        """

        key = situation_key(situation)
        team = possessing_team(self.possessing_teams, key)
        if self.cache and key in self._memo:
            return self._memo[key]

        if self.raw_states is not None and key in self.raw_states:
            raw = self.raw_states[key]
        else:
            raw = end_state_features(situation.tracking, team, self.state_frames)

        state = normalize_state(raw, self.scaling)
        if self.cache:
            self._memo[key] = state

        return state

    def state_trajectory(self, situation: Situation) -> NDArray[np.float64]:
        """(T, len(FEATURE_NAMES)): row t is the normalised end state of the situation's
        first t + 1 frames, the ``state`` a situation cut there would have. The first
        ``min_frames(state_frames) - 1`` rows are not finite."""

        team = possessing_team(self.possessing_teams, situation_key(situation))
        raw = end_state_trajectory(situation.tracking, team, self.state_frames)
        return normalize_state(raw, self.scaling)

    def fitted_parameters(self) -> dict[str, float]:
        """The scaling, by name."""

        return self.scaling.parameters()

    @property
    def window(self) -> int:
        """No warping band: the one end-state frame is compared with the other's."""

        return 0

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The y features, or none if the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(1, len(FEATURE_NAMES)): the end state as the one frame ``cost_terms`` reads."""

        return self.state(situation)[None]

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The Euclidean distance over every end-state feature, as one ``norm`` term."""

        if features != len(FEATURES):
            raise ValueError(f"expected {len(FEATURES)} feature columns, got {features}")
        return [CostTerm(tuple(range(features)), 1.0, "norm")]

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches by the DTW kernel."""

        versions = query_versions(self.frame_features(query), self.mirror_columns)
        if not candidates:
            return np.empty(0)

        terms = self.cost_terms(len(FEATURES))

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = np.stack([self.frame_features(candidate) for candidate in batch], axis=-1)
            return nearer(
                [grouped_cost_dtw(version, stacked, terms, self.window) for version in versions]
            )

        return in_chunks(chunk, candidates)
