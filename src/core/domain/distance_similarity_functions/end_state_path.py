"""End-state path distance: ``end_state``'s features, frame by frame, under one DTW.

Each frame of a situation gets the 37 end-state features of that frame alone (``end_state_frames``,
not averaged). They are scaled, grouped and weighted as in ``InteractionAwareDistance``: the
``multi_agent`` features keep their pitch-geometry scales and ``FeatureWeights``, the carrier
features their local scales and ``InteractionWeights``, and the features only ``end_state`` has
get scales of the same two kinds and weights of their own (``EndStatePathWeights``). A frame
pair's cost is the weighted mean over the groups of each group's RMS difference; a group that is
undefined in either frame (a velocity before its lag, a carrier feature without a carrier) adds
neither cost nor weight, and ``carrier_assigned`` is the carrier flag. One banded DTW aligns the
two sequences of frames. Situations must be oriented so the team in possession attacks +x, and
the possessing team is given per situation through ``possessing_teams``, as for
``MultiAgentDistance``. The distance is mirror-invariant by default (``mirror``, D29).

Groups, scales and how it relates to ``end_state``: ``docs/methods/end_state_path.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    Situation,
    SituationKey,
    situation_key,
)

from .ball_dtw import DEFAULT_WINDOW_FRAMES, check_last_frames, check_window, last_rows
from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .dtw.weighted_mean_bounds import variable_weight_envelope, variable_weight_lower_bounds
from .end_state import FEATURE_NAMES as END_STATE_FEATURE_NAMES
from .end_state import end_state_frames
from .interaction import INTERACTION_FEATURES, InteractionScales, InteractionWeights
from .mirror import nearer, query_versions
from .multi_agent import FEATURES as SHAPE_FEATURES
from .multi_agent import FeatureWeights, group_columns, possessing_team

INTERACTION_SCALES = dict(zip(INTERACTION_FEATURES, InteractionScales().as_array(), strict=True))
PLAYER_SPRINT_MS = InteractionScales().closing_speed_ms
FIRM_PASS_MS = 20.0
NEAR_BALL_M = InteractionScales().pressure_m
PLAYERS_PER_TEAM = 11
GOAL_ANGLE_RANGE_RAD = np.pi / 2

# name -> (normalisation scale, group): ``multi_agent``'s features, then the carrier features of
# ``interaction``, then the ones only ``end_state`` has.
FEATURES: dict[str, tuple[float, str]] = {
    **SHAPE_FEATURES,
    **{name: (INTERACTION_SCALES[name], group) for name, group in INTERACTION_FEATURES.items()},
    "ball_velocity_x": (FIRM_PASS_MS, "ball_motion"),
    "ball_velocity_y": (FIRM_PASS_MS, "ball_motion"),
    "ball_speed": (FIRM_PASS_MS, "ball_motion"),
    "goal_distance": (PITCH_LENGTH_M, "ball_geometry"),
    "goal_angle": (GOAL_ANGLE_RANGE_RAD, "ball_geometry"),
    "touchline_distance": (PITCH_WIDTH_M, "ball_geometry"),
    "att_most_advanced_x": (PITCH_LENGTH_M, "attacking_line"),
    "att_centroid_velocity_x": (PLAYER_SPRINT_MS, "team_motion"),
    "att_centroid_velocity_y": (PLAYER_SPRINT_MS, "team_motion"),
    "def_centroid_velocity_x": (PLAYER_SPRINT_MS, "team_motion"),
    "def_centroid_velocity_y": (PLAYER_SPRINT_MS, "team_motion"),
    "nearest_defender_distance": (NEAR_BALL_M, "nearest_players"),
    "nearest_attacker_distance": (NEAR_BALL_M, "nearest_players"),
    "defenders_within_5m": (PLAYERS_PER_TEAM, "players_near_ball"),
    "defenders_within_10m": (PLAYERS_PER_TEAM, "players_near_ball"),
    "attackers_within_10m": (PLAYERS_PER_TEAM, "players_near_ball"),
    "defenders_goal_side": (PLAYERS_PER_TEAM, "goal_side"),
    "attackers_ahead_of_ball": (PLAYERS_PER_TEAM, "goal_side"),
    "defenders_in_shooting_cone": (PLAYERS_PER_TEAM, "goal_side"),
}
FEATURE_NAMES = tuple(FEATURES)
FEATURE_SCALES = np.array([scale for scale, _ in FEATURES.values()])
END_STATE_COLUMNS = [END_STATE_FEATURE_NAMES.index(name) for name in FEATURE_NAMES]
CARRIER_FLAG_COLUMN = END_STATE_FEATURE_NAMES.index("carrier_assigned")
# The features a left-right reflection negates: the y coordinates and y velocities.
MIRROR_COLUMNS = tuple(column for column, name in enumerate(FEATURE_NAMES) if name.endswith("_y"))
GROUPS = group_columns([group for _, group in FEATURES.values()])
# The groups that some frames do not define: velocities before their lag, carrier features
# without a carrier. Every ``multi_agent`` group is defined in every frame.
SOMETIMES_UNDEFINED_GROUPS = ("pressure", "support", "closing_speed", "ball_motion", "team_motion")


@dataclass(frozen=True)
class EndStatePathWeights:
    """Per-group weights for the groups only ``end_state`` has. Provisional and untuned: each
    counts as much as a ``multi_agent`` group."""

    ball_motion: float = 1.0
    ball_geometry: float = 1.0
    attacking_line: float = 1.0
    team_motion: float = 1.0
    nearest_players: float = 1.0
    players_near_ball: float = 1.0
    goal_side: float = 1.0

    def __post_init__(self) -> None:
        weights = [getattr(self, weight_field.name) for weight_field in fields(self)]
        if any(not np.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError(f"weights must be finite and >= 0: {self}")


@dataclass(frozen=True)
class _Representation:
    features: NDArray[np.float64]  # (T, len(FEATURE_NAMES)) scaled; NaN = undefined
    carrier_assigned: NDArray[np.bool_]  # (T,)


@dataclass(frozen=True)
class EndStatePathDistance:
    """DistanceFunction: one DTW over two situations' per-frame end-state features.

    ``possessing_teams`` maps ``situation_key(situation)`` to "Home" or "Away", as for
    ``MultiAgentDistance``. Situations must be orientation-normalised and of equal length.

    ``cache=True`` remembers each situation's features by that same key; only use it when the
    key identifies one fixed situation (as in an evaluation run). ``last_frames`` compares only
    that many frames at the end of each situation; the features are still computed from all of it.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    window: int = DEFAULT_WINDOW_FRAMES
    shape_weights: FeatureWeights = field(default_factory=FeatureWeights)
    interaction_weights: InteractionWeights = field(default_factory=InteractionWeights)
    end_state_weights: EndStatePathWeights = field(default_factory=EndStatePathWeights)
    cache: bool = False
    mirror_invariant: bool = True
    last_frames: int | None = None
    _memo: dict[SituationKey, _Representation] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        check_window(self.window)
        check_last_frames(self.last_frames)

    def representation(self, situation: Situation) -> _Representation:
        """The situation's scaled per-frame features and carrier flags, the last
        ``last_frames`` of them."""

        key = situation_key(situation)
        if self.cache and key in self._memo:
            return self._memo[key]

        team = possessing_team(self.possessing_teams, key)
        raw = end_state_frames(situation.tracking, team)
        representation = _Representation(
            features=last_rows(raw[:, END_STATE_COLUMNS] / FEATURE_SCALES, self.last_frames),
            carrier_assigned=last_rows(raw[:, CARRIER_FLAG_COLUMN] == 1, self.last_frames),
        )
        if self.cache:
            self._memo[key] = representation

        return representation

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The y features, or none if the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    @property
    def flag_weight(self) -> float:
        """The weight of the carrier-status term (frames whose flags differ)."""

        return float(self.interaction_weights.carrier_status)

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(T, len(FEATURE_NAMES)): the scaled per-frame features, NaN where undefined."""

        return self.representation(situation).features

    def frame_features_and_flags(
        self, situation: Situation
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """``frame_features`` and, per frame, whether a ball carrier is assigned."""

        representation = self.representation(situation)
        return representation.features, representation.carrier_assigned

    def cost_terms(self, features: int) -> list[CostTerm]:
        """One RMS term per group with a weight; the sometimes-undefined groups count only
        where both frames define them."""

        if features != len(FEATURE_NAMES):
            raise ValueError(f"expected {len(FEATURE_NAMES)} feature columns, got {features}")

        group_weights = self.group_weights()
        return [
            CostTerm(
                tuple(columns),
                weight,
                "rms_if_defined" if group in SOMETIMES_UNDEFINED_GROUPS else "rms",
            )
            for group, columns in GROUPS.items()
            if (weight := group_weights[group]) != 0
        ]

    def group_weights(self) -> dict[str, float]:
        """Every group's weight, from the three weight sets."""

        weight_sets = (self.shape_weights, self.interaction_weights, self.end_state_weights)
        return {
            weight_field.name: float(getattr(weights, weight_field.name))
            for weights in weight_sets
            for weight_field in fields(weights)
        }

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches by the DTW kernel."""

        query_features, query_flags = self.frame_features_and_flags(query)
        if not candidates:
            return np.empty(0)

        versions = query_versions(query_features, self.mirror_columns)
        terms = self.cost_terms(len(FEATURE_NAMES))

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked, stacked_flags = self._stacked(len(query_features), batch)
            return nearer(
                [
                    grouped_cost_dtw(
                        version,
                        stacked,
                        terms,
                        self.window,
                        query_flags=query_flags,
                        candidate_flags=stacked_flags,
                        flag_weight=self.flag_weight,
                    )
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance (``weighted_mean_bounds``)."""

        query_features, query_flags = self.frame_features_and_flags(query)
        if not candidates:
            return np.empty(0)

        versions = query_versions(query_features, self.mirror_columns)
        terms = self.cost_terms(len(FEATURE_NAMES))
        envelopes = [
            variable_weight_envelope(version, terms, self.window, query_flags)
            for version in versions
        ]

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked, stacked_flags = self._stacked(len(query_features), batch)
            return nearer(
                [
                    variable_weight_lower_bounds(
                        version,
                        stacked,
                        terms,
                        self.window,
                        query_flags=query_flags,
                        candidate_flags=stacked_flags,
                        flag_weight=self.flag_weight,
                        envelope=envelope,
                    )
                    for version, envelope in zip(versions, envelopes, strict=True)
                ]
            )

        return in_chunks(chunk, candidates)

    def _stacked(
        self, query_frames: int, candidates: Sequence[Situation]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The candidates' features (n, F, B) and carrier flags (n, B); each candidate must
        have ``query_frames`` frames."""

        representations = [self.representation(candidate) for candidate in candidates]
        for representation in representations:
            if len(representation.features) != query_frames:
                raise ValueError(
                    "situations must have equal length, "
                    f"got {query_frames} and {len(representation.features)}"
                )

        return (
            np.stack([representation.features for representation in representations], axis=-1),
            np.stack(
                [representation.carrier_assigned for representation in representations], axis=-1
            ),
        )
