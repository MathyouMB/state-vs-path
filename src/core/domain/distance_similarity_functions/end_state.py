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

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import SituationKey, TrackingSequence

from .composed import (
    STATE_FRAMES,
    DistanceSpec,
    EndState,
    StateDistance,
    WeightedGroup,
    raw_state_trajectory,
    shape_features,
)
from .features import (
    AROUND_BALL_CONTEXT,
    ATTACKING_LINE,
    BALL_MOTION,
    BALL_POSITION,
    CARRIER_STATUS,
    CLOSING_SPEED,
    DEFAULT_VELOCITY_LAG_FRAMES,
    DEFENSIVE_LINE,
    DEFENSIVE_PRESSURE,
    OFFENSIVE_SUPPORT,
    PITCH_CONTEXT,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    TEAM_MOTION,
    group_features,
    validated_frames,
)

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

# The ball carrier's features are undefined in a frame with no ball carrier; if no carrier is
# assigned in any of the last frames, each takes its mean over the corpus, and
# ``carrier_assigned`` (0) records that no one was on the ball.
UNDEFINED_VALUES: dict[str, float] = {
    "pressure": 7.5,
    "support_nearest": 10.0,
    "support_mean3": 14.0,
    "closing_speed": 1.1,
}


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

    if len(tracking.timestamps) < min_frames(state_frames):
        raise ValueError(
            f"need at least {min_frames(state_frames)} frames, got {len(tracking.timestamps)}"
        )

    frames = validated_frames(tracking, possessing_team)
    shape_features(frames)  # validates the players
    return raw_state_trajectory(frames, END_STATE_FEATURES, state_frames, min_frames(state_frames))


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


def end_state_spec(state_frames: int = STATE_FRAMES, mirror_invariant: bool = True) -> DistanceSpec:
    """The end-state distance: the Euclidean distance between the 14 groups' features averaged
    over the last ``state_frames`` frames, each divided by its spread over the corpus."""

    return DistanceSpec(
        name="end_state",
        groups=tuple(WeightedGroup(group) for group in END_STATE_GROUPS),
        time=EndState(state_frames),
        frame_cost="euclidean",
        scales=FEATURES,
        undefined_values=UNDEFINED_VALUES,
        mirror_invariant=mirror_invariant,
    )


class EndStateDistance(StateDistance):
    """DistanceFunction: Euclidean distance between two situations' end states, the
    ``end_state_spec`` distance.

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``situation_key(situation)`` to the team in
    possession, "Home" or "Away". ``state_frames`` is how many of the last frames are averaged.
    With ``cache=True`` each state is computed once per ``(match_id, situation id)`` key; only
    use that when the key identifies one fixed situation (as in an evaluation run).
    """

    def __init__(
        self,
        possessing_teams: Mapping[SituationKey, str],
        state_frames: int = STATE_FRAMES,
        cache: bool = False,
        mirror_invariant: bool = True,
    ) -> None:
        self.mirror_invariant = mirror_invariant
        super().__init__(
            end_state_spec(state_frames, mirror_invariant), possessing_teams, cache=cache
        )
