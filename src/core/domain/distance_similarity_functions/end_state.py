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
    Situation,
    SituationKey,
    TrackingSequence,
    situation_key,
)

from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .features import (
    AROUND_BALL_CONTEXT,
    ATTACKING_LINE,
    BALL_MOTION,
    BALL_MOTION_OVER_1S,
    BALL_PEAK_SPEED,
    BALL_POSITION,
    BALL_PROGRESS,
    BALL_START,
    BOX_PRESENCE,
    BYLINE,
    CARRIER_MOTION,
    CARRIER_STATUS,
    CLOSING_SPEED,
    DEFAULT_VELOCITY_LAG_FRAMES,
    DEFENSIVE_LINE,
    DEFENSIVE_PRESSURE,
    NEAREST_DEFENDER_POSITION,
    NEAREST_DEFENDERS,
    OFFENSIVE_SUPPORT,
    OFFSIDE_LINE,
    PASSING_LANES,
    PITCH_CONTEXT,
    PLAYER_SPEED,
    RELATIVE_LINES,
    SPACE_CONTROL,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    TEAM_MOTION,
    TEAM_MOTION_OVER_1S,
    Feature,
    feature_columns,
    group_features,
    validated_frames,
)
from .mirror import nearer, query_versions
from .multi_agent import possessing_team, shape_features

STATE_FRAMES = round(0.2 / FRAME_SECONDS)
VELOCITY_LAG_FRAMES = DEFAULT_VELOCITY_LAG_FRAMES


def min_frames(state_frames: int) -> int:
    """The fewest frames with an end state: those it averages, and the lag of the first one's
    velocity."""

    return state_frames + VELOCITY_LAG_FRAMES


MIN_FRAMES = min_frames(STATE_FRAMES)

# The groups the end state summarises, every feature of each, in the order of its columns.
END_STATE_GROUPS = (
    BALL_POSITION,
    BALL_MOTION,
    PITCH_CONTEXT,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    DEFENSIVE_LINE,
    ATTACKING_LINE,
    TEAM_MOTION,
    AROUND_BALL_CONTEXT,
    DEFENSIVE_PRESSURE,
    OFFENSIVE_SUPPORT,
    CLOSING_SPEED,
    CARRIER_STATUS,
)
END_STATE_FEATURES = group_features(END_STATE_GROUPS)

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
FEATURE_NAMES = tuple(feature.name for feature in END_STATE_FEATURES)
FEATURE_SCALES = np.array([FEATURES[name] for name in FEATURE_NAMES])
# The features a left-right reflection negates: the y coordinates and y velocities.
MIRROR_COLUMNS = tuple(
    column for column, feature in enumerate(END_STATE_FEATURES) if feature.mirrored
)

# The features tried for the end state and left out, by the row of
# ``docs/methods/end_state_development.md`` (section 5) that scored them. They are rebuilt from
# the log's descriptions; the experiments' own code was not kept (``docs/methods/features.md``).
REJECTED_FEATURES: dict[str, tuple[Feature, ...]] = {
    "byline distance": BYLINE.features,
    "offside line (the duplicate defensive line)": OFFSIDE_LINE.features,
    "carrier's velocity": CARRIER_MOTION.features,
    "ball velocity over 1 s": BALL_MOTION_OVER_1S.features,
    "open passing lanes": PASSING_LANES.features,
    "team centroid velocity over 1 s": TEAM_MOTION_OVER_1S.features,
    "Voronoi space control": SPACE_CONTROL.features,
    "mean player speed per team": PLAYER_SPEED.features,
    "nearest defender's position relative to the ball": NEAREST_DEFENDER_POSITION.features,
    "2nd and 3rd nearest defender, mean of the nearest 3": NEAREST_DEFENDERS.features,
    "ball's start state": BALL_START.features,
    "relative lines": RELATIVE_LINES.features,
    "Voronoi control of the pitch, third and box only": SPACE_CONTROL.named(
        "attacking_control_pitch", "attacking_control_final_third", "attacking_control_box"
    ),
    "ball progress over the window": BALL_PROGRESS.features,
    "players in the box, attackers in the attacking third": BOX_PRESENCE.features,
    "Voronoi control near and ahead of the ball": SPACE_CONTROL.named(
        "attacking_control_near_ball", "attacking_control_ahead_of_ball"
    ),
    "ball's peak speed and start speed": (
        *BALL_PEAK_SPEED.features,
        *BALL_START.named("start_ball_speed"),
    ),
    "forward passing lanes + control ahead of the ball": (
        *PASSING_LANES.named("open_forward_passing_lanes"),
        *SPACE_CONTROL.named("attacking_control_ahead_of_ball"),
    ),
}

# The ball carrier's features. They are undefined in a frame with no ball carrier; if no
# carrier is assigned in any of the last frames, each takes its mean over the corpus
# (``UNDEFINED_VALUES``), and ``carrier_assigned`` (0) records that no one was on the ball.
CARRIER_FEATURES = group_features((DEFENSIVE_PRESSURE, OFFENSIVE_SUPPORT, CLOSING_SPEED))
CARRIER_FEATURE_NAMES = tuple(feature.name for feature in CARRIER_FEATURES)
UNDEFINED_VALUES: dict[str, float] = {
    "pressure": 7.5,
    "support_nearest": 10.0,
    "support_mean3": 14.0,
    "closing_speed": 1.1,
}


def _per_frame_values(
    tracking: TrackingSequence, possessing_team: str, state_frames: int
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    """Every frame's values of the features that are averaged as they are, by name (the
    velocities NaN before ``VELOCITY_LAG_FRAMES``), and the (T, len(CARRIER_FEATURES))
    carrier features (NaN in frames without a carrier)."""

    if len(tracking.timestamps) < min_frames(state_frames):
        raise ValueError(
            f"need at least {min_frames(state_frames)} frames, got {len(tracking.timestamps)}"
        )

    frames = validated_frames(tracking, possessing_team)
    shape_features(frames)  # validates the players

    # The carrier features first: their timestamp check comes before the velocities'. They are
    # stored column by column, as before: the order in which a window's values are summed
    # depends on it, and the recorded results were computed this way.
    carrier_values = np.asfortranarray(feature_columns(frames, CARRIER_FEATURES))
    per_frame = {
        feature.name: feature.values(frames)
        for feature in END_STATE_FEATURES
        if feature.name not in CARRIER_FEATURE_NAMES
    }
    return per_frame, carrier_values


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
    summary |= dict(
        zip(CARRIER_FEATURE_NAMES, _mean_where_defined(carrier_windows, -1).T, strict=True)
    )

    trajectory = np.full((len(plain), len(FEATURE_NAMES)), np.nan)
    first = min_frames(state_frames) - 1
    windows_before_first = first - (state_frames - 1)
    trajectory[first:] = np.column_stack(
        [summary[name][windows_before_first:] for name in FEATURE_NAMES]
    )
    return trajectory


def normalize_state(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Raw end-state features (one state, or one per row), undefined carrier features
    filled in, divided by the scales."""

    filled = features.copy()
    for name, value in UNDEFINED_VALUES.items():
        column = filled[..., FEATURE_NAMES.index(name)]
        column[np.isnan(column)] = value

    normalized: NDArray[np.float64] = filled / FEATURE_SCALES
    return normalized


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
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    state_frames: int = STATE_FRAMES
    cache: bool = False
    mirror_invariant: bool = True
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

        state = normalize_state(end_state_features(situation.tracking, team, self.state_frames))
        if self.cache:
            self._memo[key] = state

        return state

    def state_trajectory(self, situation: Situation) -> NDArray[np.float64]:
        """(T, len(FEATURE_NAMES)): row t is the normalised end state of the situation's
        first t + 1 frames, the ``state`` a situation cut there would have. The first
        ``min_frames(state_frames) - 1`` rows are not finite."""

        team = possessing_team(self.possessing_teams, situation_key(situation))
        raw = end_state_trajectory(situation.tracking, team, self.state_frames)
        return normalize_state(raw)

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
