"""The distance platform: a distance is a ``DistanceSpec`` (which feature groups, weighted how,
compared along a DTW path or as an end state) and ``distance_from_spec`` turns it into a
distance. Everything else is shared: validating the tracking, computing and scaling the
features, mirror invariance, caching, the batched kernels and the lower bounds.

How a spec maps to the frame cost, and the specs of the named distances:
``docs/methods/distance_specs.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from soccer_situation_domain import (
    FRAME_SECONDS,
    Situation,
    SituationKey,
    situation_key,
    slice_tracking,
)

from .checks import (
    DEFAULT_WINDOW_FRAMES,
    check_feature_frames,
    check_last_frames,
    check_window,
    last_rows,
    validated_ball,
)
from .dtw.banded import CostTerm, TermKind, grouped_cost_dtw, in_chunks
from .dtw.lower_bounds import grouped_cost_lower_bounds, query_envelope
from .dtw.reference import dtw_from_cost_matrix
from .dtw.weighted_mean_bounds import variable_weight_envelope, variable_weight_lower_bounds
from .features import (
    BALL_POSITION,
    DEFAULT_MAX_CARRIER_DISTANCE_M,
    DEFAULT_VELOCITY_LAG_FRAMES,
    DEFENSIVE_LINE,
    FEATURE_GROUPS,
    TEAM_CENTROIDS,
    TEAM_COMPACTNESS,
    TEAM_EXTENT,
    Feature,
    FeatureGroup,
    Frames,
    feature_columns,
    group_features,
    validated_frames,
)
from .mirror import nearer, query_versions

STATE_FRAMES = round(0.2 / FRAME_SECONDS)

# What a distance needs tracked: the ball only, or the ball and enough of both teams.
Tracking = Literal["ball", "ball_and_players"]
# How two frames' features become one cost: the weighted mean of the groups' RMS differences,
# or the Euclidean distance over every feature.
FrameCost = Literal["weighted_rms", "euclidean"]
# Which situation of a pair a ball-tracking error names: the query "a" or the candidate "b".
Role = Literal["a", "b"]

# The ball and team-shape features. Computing them checks the players' tracking.
TEAM_SHAPE_FEATURES = group_features(
    (BALL_POSITION, TEAM_CENTROIDS, TEAM_COMPACTNESS, TEAM_EXTENT, DEFENSIVE_LINE)
)


def possessing_team(possessing_teams: Mapping[SituationKey, str], key: SituationKey) -> str:
    """The team in possession in situation ``key``; a ``KeyError`` naming it if unknown."""

    if key not in possessing_teams:
        raise KeyError(f"no possessing team for situation {key}")
    return possessing_teams[key]


def shape_features(frames: Frames) -> NDArray[np.float64]:
    """(T, len(TEAM_SHAPE_FEATURES)) raw ball and team-shape features of `frames`; a
    ``MissingPlayerObservationError`` if too few players are tracked, a ``ValueError`` for
    infinite positions."""

    features = feature_columns(frames, TEAM_SHAPE_FEATURES)
    if not np.isfinite(features).all():
        raise ValueError("tracking contains infinite values")

    return features


def carrier_first_columns(
    frames: Frames,
    features: Sequence[Feature],
    known: Mapping[str, NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:
    """``feature_columns(frames, features)``, computing the features that need a ball carrier
    first, so that their timestamp check comes before the velocities'. ``known`` holds values
    already computed, by feature name."""

    by_name = dict(known or {})
    for feature in sorted(features, key=lambda feature: not feature.undefined_without_carrier):
        if feature.name not in by_name:
            by_name[feature.name] = feature.values(frames)

    return np.column_stack([by_name[feature.name] for feature in features])


@dataclass(frozen=True)
class WeightedGroup:
    """A feature group a distance compares, and its weight in the frame cost."""

    group: FeatureGroup
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weight) and self.weight >= 0):
            raise ValueError(f"{self.group.name}: weight must be finite and >= 0: {self.weight}")


@dataclass(frozen=True)
class Dtw:
    """Compare the frames, aligned by a DTW within a band of ``band_frames``: every frame, or
    only the last ``last_frames`` of each situation. The features are computed from all of
    the situation, or, with ``feature_frames``, from only its last ``feature_frames`` frames,
    so that nothing before them can change a compared value."""

    band_frames: int = DEFAULT_WINDOW_FRAMES
    last_frames: int | None = None
    feature_frames: int | None = None

    def __post_init__(self) -> None:
        check_window(self.band_frames)
        check_last_frames(self.last_frames)
        check_feature_frames(self.feature_frames, self.last_frames)


@dataclass(frozen=True)
class EndState:
    """Compare one state: each feature averaged over the last ``frames`` frames."""

    frames: int = STATE_FRAMES

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError(f"state_frames must be >= 1, got {self.frames}")


@dataclass(frozen=True)
class FrameFlag:
    """A 0/1 feature compared as a flag: frames whose flags differ add ``weight`` to the cost."""

    feature: Feature
    weight: float = 0.0


@dataclass(frozen=True)
class DistanceSpec:
    """A distance, as data: the features it compares and how.

    ``scales`` and ``undefined_values`` are by feature name. A feature is divided by its own
    ``scale`` unless ``scales`` names it. In an end state, a feature left undefined (a carrier
    feature with no carrier in the last frames) takes its ``undefined_values`` value.
    """

    name: str
    groups: tuple[WeightedGroup, ...]
    time: Dtw | EndState = Dtw()
    frame_cost: FrameCost = "weighted_rms"
    scales: Mapping[str, float] = field(default_factory=dict)
    undefined_values: Mapping[str, float] = field(default_factory=dict)
    flag: FrameFlag | None = None
    mirror_invariant: bool = True
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES

    def __post_init__(self) -> None:
        if not self.groups:
            raise ValueError(f"{self.name}: a distance needs at least one feature group")

        unknown = set(self.scales) - set(self.feature_names)
        if unknown:
            raise ValueError(f"{self.name}: scales for features it does not compare: {unknown}")

        invalid = [
            name for name, scale in self.scales.items() if not (np.isfinite(scale) and scale > 0)
        ]
        if invalid:
            raise ValueError(
                f"{self.name}: each scale must be finite and > 0, not those of {invalid}"
            )
        if self.flag is not None and isinstance(self.time, EndState):
            raise ValueError(f"{self.name}: an end state cannot compare a flag")
        if self.frame_cost == "weighted_rms" and not self.cost_terms and not self.flag:
            raise ValueError(f"{self.name}: weights must give some group a weight above 0")

    @cached_property
    def features(self) -> tuple[Feature, ...]:
        return group_features([weighted.group for weighted in self.groups])

    @cached_property
    def tracking(self) -> Tracking:
        """What it needs tracked: the ball only if it reads nothing but the ball position, and
        compares no flag."""

        if self.flag is None and all(
            feature in BALL_POSITION.features for feature in self.features
        ):
            return "ball"
        return "ball_and_players"

    @cached_property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(feature.name for feature in self.features)

    @cached_property
    def feature_scales(self) -> NDArray[np.float64]:
        return np.array([self.scales.get(feature.name, feature.scale) for feature in self.features])

    @cached_property
    def window(self) -> int:
        """The DTW band, or 0 for an end state (one frame against one frame)."""

        return self.time.band_frames if isinstance(self.time, Dtw) else 0

    @cached_property
    def mirror_columns(self) -> tuple[int, ...]:
        """The columns a left-right reflection negates, or none if not mirror-invariant."""

        if not self.mirror_invariant:
            return ()
        return tuple(column for column, feature in enumerate(self.features) if feature.mirrored)

    @cached_property
    def cost_terms(self) -> list[CostTerm]:
        """The frame cost over the feature columns, in order."""

        if self.frame_cost == "euclidean":
            return [CostTerm(tuple(range(len(self.features))), 1.0, "norm")]

        terms, start = [], 0
        for weighted in self.groups:
            columns = tuple(range(start, start + len(weighted.group.features)))
            start += len(columns)
            if weighted.weight != 0:
                kind: TermKind = "rms" if weighted.group.always_defined else "rms_if_defined"
                terms.append(CostTerm(columns, weighted.weight, kind))

        return terms


def flag_group_name(flag: FrameFlag) -> str | None:
    """The feature group a flag's feature belongs to, or None."""

    for group in FEATURE_GROUPS.values():
        if flag.feature in group.features:
            return group.name
    return None


def spec_with(
    spec: DistanceSpec,
    *,
    name: str | None = None,
    weights: Mapping[str, float] | None = None,
    band_frames: int | None = None,
    state_frames: int | None = None,
    scales: Mapping[str, float] | None = None,
    flag_weight: float | None = None,
    mirror_invariant: bool | None = None,
    max_carrier_distance: float | None = None,
    velocity_lag_frames: int | None = None,
) -> DistanceSpec:
    """`spec` with the settings given changed: its name, some groups' weights (by group name; a
    flag's weight under its feature's group, as a config writes it),
    its DTW band or end-state frames, some features' scales, its flag's weight, mirroring or
    the carrier settings. The rest stays as it is."""

    groups, flag = spec.groups, spec.flag
    if weights is not None:
        flag_group = None if flag is None else flag_group_name(flag)
        unknown = set(weights) - {weighted.group.name for weighted in groups} - {flag_group}
        if unknown:
            raise ValueError(f"{spec.name} compares no groups {sorted(unknown)}")

        groups = tuple(
            WeightedGroup(weighted.group, weights.get(weighted.group.name, weighted.weight))
            for weighted in groups
        )

        if flag is not None and flag_group is not None and flag_group in weights:
            flag = replace(flag, weight=weights[flag_group])

    time = spec.time
    if band_frames is not None:
        if not isinstance(time, Dtw):
            raise ValueError(f"{spec.name} compares one state, so it has no DTW band")
        time = replace(time, band_frames=band_frames)

    if state_frames is not None:
        if not isinstance(time, EndState):
            raise ValueError(f"{spec.name} is not an end state")
        time = EndState(state_frames)

    if flag_weight is not None:
        if flag is None:
            raise ValueError(f"{spec.name} compares no flag")
        flag = replace(flag, weight=flag_weight)

    return replace(
        spec,
        name=spec.name if name is None else name,
        groups=groups,
        time=time,
        scales=spec.scales if scales is None else {**spec.scales, **scales},
        flag=flag,
        mirror_invariant=spec.mirror_invariant if mirror_invariant is None else mirror_invariant,
        max_carrier_distance=(
            spec.max_carrier_distance if max_carrier_distance is None else max_carrier_distance
        ),
        velocity_lag_frames=(
            spec.velocity_lag_frames if velocity_lag_frames is None else velocity_lag_frames
        ),
    )


@dataclass(frozen=True)
class FeatureTable:
    """Raw feature values computed once for many situations, so that several distances can
    share them: by situation key, a (T, F) array whose columns are the features ``names``."""

    names: tuple[str, ...]
    values: Mapping[SituationKey, NDArray[np.float64]]

    def column_indices(self, names: Sequence[str]) -> list[int]:
        """The columns of the features ``names``, in that order; a ``KeyError`` for any the
        table lacks."""

        missing = [name for name in names if name not in self.names]
        if missing:
            raise KeyError(f"the feature table has no columns {missing}")

        return [self.names.index(name) for name in names]

    def select(self, names: Sequence[str]) -> FeatureTable:
        """The table with only the features ``names``, in that order."""

        columns = self.column_indices(names)
        return FeatureTable(
            tuple(names), {key: rows[:, columns] for key, rows in self.values.items()}
        )

    def last(self, frames: int) -> FeatureTable:
        """The table with only each situation's last ``frames`` frames."""

        return FeatureTable(
            self.names, {key: last_rows(rows, frames) for key, rows in self.values.items()}
        )

    def raw(self, key: SituationKey, names: Sequence[str]) -> NDArray[np.float64]:
        """(T, len(names)): situation ``key``'s values of the features ``names``; a ``KeyError``
        naming a situation the table lacks."""

        if key not in self.values:
            raise KeyError(f"the feature table has no situation {key}")

        rows: NDArray[np.float64] = self.values[key][:, self.column_indices(names)]
        return rows


@dataclass(frozen=True)
class Representation:
    """One situation as a distance compares it: (T, F) scaled features (NaN where undefined;
    one row for an end state) and, for a distance with a flag, (T,) flags."""

    features: NDArray[np.float64]
    flags: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class StateRepresentation(Representation):
    """A ``Representation`` of one state: ``features`` is ``state`` as one row."""

    state: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))


def reference_frame_costs(
    a: Representation, b: Representation, terms: Sequence[CostTerm], flag_weight: float
) -> NDArray[np.float64]:
    """(n, m) frame costs of every pair of frames, term by term, summing each term's squared
    differences column by column as the batched kernel does."""

    total = np.zeros((len(a.features), len(b.features)))
    weight = np.zeros_like(total)
    for term in terms:
        squared = np.zeros_like(total)
        for column in term.columns:
            squared = squared + (a.features[:, None, column] - b.features[None, :, column]) ** 2

        cost = np.sqrt(squared if term.kind == "norm" else squared / len(term.columns))

        if term.kind == "rms_if_defined":
            defined = ~np.isnan(cost)
            total += np.where(defined, term.weight * cost, 0.0)
            weight += term.weight * defined
        else:
            total += term.weight * cost
            weight += term.weight

    if a.flags is not None and b.flags is not None:
        total += flag_weight * (a.flags[:, None] != b.flags[None, :])
        weight += flag_weight

    costs: NDArray[np.float64] = total / weight
    return costs


class ComposedDistance:
    """DistanceFunction: a ``DistanceSpec`` made a distance.

    ``possessing_teams`` maps ``situation_key(situation)`` to the team in possession, "Home" or
    "Away"; a ball-only distance needs none. Situations must be orientation-normalised.
    ``cache=True`` remembers each situation's representation by that key; only use it when the
    key identifies one fixed situation (as in an evaluation run). ``last_frames``, if given,
    replaces the spec's ``Dtw.last_frames``: how many frames at the end of each situation a DTW
    distance compares (the features are still computed from all of it). ``table``, if given,
    holds every situation's raw features (``feature_table``), which the distance reads instead
    of computing them; the table must end with the frames the distance compares.
    """

    def __init__(
        self,
        spec: DistanceSpec,
        possessing_teams: Mapping[SituationKey, str] | None = None,
        *,
        cache: bool = False,
        last_frames: int | None = None,
        table: FeatureTable | None = None,
    ) -> None:
        check_last_frames(last_frames)
        if spec.tracking == "ball_and_players" and possessing_teams is None:
            raise ValueError(f"{spec.name} reads the players, so it needs the possessing teams")

        self.spec = spec
        self.possessing_teams: Mapping[SituationKey, str] = possessing_teams or {}
        self.cache = cache
        spec_last_frames = spec.time.last_frames if isinstance(spec.time, Dtw) else None
        self.last_frames = spec_last_frames if last_frames is None else last_frames
        self.table = table
        self._memo: dict[SituationKey, Representation] = {}

    def __eq__(self, other: object) -> bool:
        """Equal when they compute the same distance: the same spec, teams and settings,
        whichever class built them."""

        return isinstance(other, ComposedDistance) and (
            self.spec,
            self.possessing_teams,
            self.cache,
            self.last_frames,
        ) == (other.spec, other.possessing_teams, other.cache, other.last_frames)

    def __hash__(self) -> int:
        return hash((self.spec.name, self.cache, self.last_frames))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.spec.name}, cache={self.cache}, last_frames={self.last_frames})"

    @property
    def window(self) -> int:
        return self.spec.window

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        return self.spec.mirror_columns

    @property
    def flag_weight_or_zero(self) -> float:
        return 0.0 if self.spec.flag is None else float(self.spec.flag.weight)

    def representation(self, situation: Situation, role: Role = "a") -> Representation:
        """The situation as this distance compares it. `role` ("a" for a query, "b" for a
        candidate) only names it in a ball-tracking error."""

        if not self.cache:
            return self.build_representation(situation, role)

        key = situation_key(situation)
        if key not in self._memo:
            self._memo[key] = self.build_representation(situation, role)

        return self._memo[key]

    def build_representation(self, situation: Situation, role: Role) -> Representation:
        if self.table is not None:
            return self.table_representation(situation_key(situation))

        frames, checked = self.checked(situation, role)
        raw = carrier_first_columns(frames, self.spec.features, checked)
        flags = None
        if self.spec.flag is not None:
            flags = last_rows(self.spec.flag.feature.values(frames) != 0, self.last_frames)

        return Representation(last_rows(raw / self.spec.feature_scales, self.last_frames), flags)

    def table_representation(self, key: SituationKey) -> Representation:
        """Situation ``key``'s representation, from the raw features in ``table``."""

        assert self.table is not None
        raw = self.table.raw(key, self.spec.feature_names)
        flags = None
        if self.spec.flag is not None:
            flag_values = self.table.raw(key, [self.spec.flag.feature.name])[:, 0]
            flags = last_rows(flag_values != 0, self.last_frames)

        return Representation(last_rows(raw / self.spec.feature_scales, self.last_frames), flags)

    def raw_features(self, situation: Situation) -> NDArray[np.float64]:
        """(T, F): the situation's unscaled features, in ``spec.features`` order, once its
        tracking passed the spec's checks."""

        frames, checked = self.checked(situation, "a")
        return carrier_first_columns(frames, self.spec.features, checked)

    def checked(
        self, situation: Situation, role: Role
    ) -> tuple[Frames, dict[str, NDArray[np.float64]]]:
        """The situation's ``Frames``, once its tracking passed the spec's checks, and the
        feature values checking it computed, by name: the ball position for a ball-only
        distance, the ball and team-shape features (``shape_features``) otherwise. Both are
        computed from the frames ``observed`` keeps."""

        situation = self.observed(situation)
        if self.spec.tracking == "ball":
            positions = validated_ball(situation.tracking.ball, role)
            frames = Frames(situation.tracking, None)
            return frames, {
                feature.name: positions[:, column]
                for column, feature in enumerate(BALL_POSITION.features)
            }

        team = possessing_team(self.possessing_teams, situation_key(situation))
        frames = validated_frames(
            situation.tracking, team, self.spec.max_carrier_distance, self.spec.velocity_lag_frames
        )
        shape = shape_features(frames)
        return frames, {
            feature.name: shape[:, column] for column, feature in enumerate(TEAM_SHAPE_FEATURES)
        }

    def observed(self, situation: Situation) -> Situation:
        """The part of ``situation`` its features are computed from: all of it, or the last
        ``Dtw.feature_frames`` frames."""

        time = self.spec.time
        if not isinstance(time, Dtw) or time.feature_frames is None:
            return situation

        frames = len(situation.tracking.timestamps)
        start = max(frames - time.feature_frames, 0)
        return replace(situation, tracking=slice_tracking(situation.tracking, start, frames))

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(T, F) scaled features, the columns ``cost_terms`` reads."""

        return self.representation(situation).features

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The frame cost over ``frame_features``' columns."""

        if features != len(self.spec.features):
            raise ValueError(f"expected {len(self.spec.features)} feature columns, got {features}")
        return self.spec.cost_terms

    def __call__(self, a: Situation, b: Situation) -> float:
        """The distance, pair by pair: every frame cost, then DTW (``reference_frame_costs``);
        ``distances_to`` gives the same values in batches."""

        a_representation, b_representation = self.representation(a), self.representation(b, "b")
        self.check_lengths(len(a_representation.features), len(b_representation.features))

        versions = query_versions(a_representation.features, self.mirror_columns)
        return min(
            dtw_from_cost_matrix(
                reference_frame_costs(
                    Representation(version, a_representation.flags),
                    b_representation,
                    self.spec.cost_terms,
                    self.flag_weight_or_zero,
                ),
                self.window,
            )
            for version in versions
        )

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches by the DTW kernel."""

        query_representation = self.representation(query)
        if not candidates:
            return np.empty(0)

        versions = query_versions(query_representation.features, self.mirror_columns)
        terms = self.spec.cost_terms

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked, stacked_flags = self.stacked(len(query_representation.features), batch)
            return nearer(
                [
                    grouped_cost_dtw(
                        version,
                        stacked,
                        terms,
                        self.window,
                        query_flags=query_representation.flags,
                        candidate_flags=stacked_flags,
                        flag_weight=self.flag_weight_or_zero,
                    )
                    for version in versions
                ]
            )

        return in_chunks(chunk, candidates)

    def stacked(
        self, query_frames: int, candidates: Sequence[Situation]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None]:
        """The candidates' features (n, F, B) and flags (n, B) or None; each candidate must
        have ``query_frames`` frames."""

        representations = [self.representation(candidate, "b") for candidate in candidates]
        for representation in representations:
            self.check_lengths(query_frames, len(representation.features))

        features = np.stack([representation.features for representation in representations], -1)
        if self.spec.flag is None:
            return features, None

        flags = [representation.flags for representation in representations]
        return features, np.stack([flag for flag in flags if flag is not None], axis=-1)

    def check_lengths(self, query_frames: int, candidate_frames: int) -> None:
        if query_frames != candidate_frames:
            compared = "trajectories" if self.spec.tracking == "ball" else "situations"
            raise ValueError(
                f"{compared} must have equal length, got {query_frames} and {candidate_frames}"
            )


class DtwDistance(ComposedDistance):
    """A ``ComposedDistance`` along a DTW path, which can also bound its distances from below."""

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Per candidate, a value never larger than its distance: ``lower_bounds``, or
        ``weighted_mean_bounds`` when terms can drop out of the frame cost."""

        query_representation = self.representation(query)
        if not candidates:
            return np.empty(0)

        versions = query_versions(query_representation.features, self.mirror_columns)
        terms = self.spec.cost_terms
        if self.spec.flag is None and all(term.kind != "rms_if_defined" for term in terms):
            envelopes = [query_envelope(version, self.window) for version in versions]

            def plain_chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
                stacked, _ = self.stacked(len(query_representation.features), batch)
                return nearer(
                    [
                        grouped_cost_lower_bounds(version, stacked, terms, self.window, envelope)
                        for version, envelope in zip(versions, envelopes, strict=True)
                    ]
                )

            return in_chunks(plain_chunk, candidates)

        variable_envelopes = [
            variable_weight_envelope(version, terms, self.window, query_representation.flags)
            for version in versions
        ]

        def variable_chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked, stacked_flags = self.stacked(len(query_representation.features), batch)
            return nearer(
                [
                    variable_weight_lower_bounds(
                        version,
                        stacked,
                        terms,
                        self.window,
                        query_flags=query_representation.flags,
                        candidate_flags=stacked_flags,
                        flag_weight=self.flag_weight_or_zero,
                        envelope=envelope,
                    )
                    for version, envelope in zip(versions, variable_envelopes, strict=True)
                ]
            )

        return in_chunks(variable_chunk, candidates)


class FlaggedDtwDistance(DtwDistance):
    """A ``DtwDistance`` whose frame cost also compares a per-frame flag."""

    @property
    def flag_weight(self) -> float:
        """The weight of the flag term (frames whose flags differ)."""

        return self.flag_weight_or_zero

    def frame_features_and_flags(
        self, situation: Situation
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """``frame_features`` and, per frame, the flag."""

        representation = self.representation(situation)
        assert representation.flags is not None  # a flagged spec always gives flags
        return representation.features, representation.flags


class StateDistance(ComposedDistance):
    """A ``ComposedDistance`` of one state per situation: its features averaged over the last
    ``EndState.frames`` frames, with undefined ones filled in, then scaled."""

    def __init__(
        self,
        spec: DistanceSpec,
        possessing_teams: Mapping[SituationKey, str] | None = None,
        *,
        cache: bool = False,
    ) -> None:
        if not isinstance(spec.time, EndState):
            raise ValueError(f"{spec.name} is not an end-state distance")
        super().__init__(spec, possessing_teams, cache=cache)
        self.state_frames = spec.time.frames

    def build_representation(self, situation: Situation, role: Role) -> StateRepresentation:
        state = self.normalized(self.raw_trajectory(situation, role)[-1])
        return StateRepresentation(state[None], state=state)

    def state(self, situation: Situation) -> NDArray[np.float64]:
        """The scaled state the distance compares."""

        representation = self.representation(situation)
        assert isinstance(representation, StateRepresentation)
        return representation.state

    def state_trajectory(self, situation: Situation) -> NDArray[np.float64]:
        """(T, F): row t is the scaled state of the situation's first t + 1 frames, the
        ``state`` a situation cut there would have. The first ``min_frames - 1`` rows are not
        finite."""

        return self.normalized(self.raw_trajectory(situation, "a"))

    @property
    def min_frames(self) -> int:
        """The fewest frames with a state: those it averages, and the lag of the first one's
        velocity."""

        return self.state_frames + self.spec.velocity_lag_frames

    def raw_trajectory(self, situation: Situation, role: Role) -> NDArray[np.float64]:
        """(T, F): row t is the raw state of the first t + 1 frames, NaN before
        ``min_frames - 1``."""

        frames_tracked = len(situation.tracking.timestamps)
        if frames_tracked < self.min_frames:
            raise ValueError(f"need at least {self.min_frames} frames, got {frames_tracked}")

        frames, _ = self.checked(situation, role)
        return raw_state_trajectory(
            frames,
            self.spec.features,
            self.state_frames,
            self.min_frames,
        )

    def normalized(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """Raw states (one, or one per row), undefined features filled in, divided by the
        scales."""

        filled = raw.copy()
        for name, value in self.spec.undefined_values.items():
            column = filled[..., self.spec.feature_names.index(name)]
            column[np.isnan(column)] = value

        normalized: NDArray[np.float64] = filled / self.spec.feature_scales
        return normalized


def raw_state_trajectory(
    frames: Frames, features: Sequence[Feature], state_frames: int, min_frames: int
) -> NDArray[np.float64]:
    """(T, len(features)): row t is the mean of each feature over the ``state_frames`` frames
    up to t (a carrier feature over the frames that define it), NaN before ``min_frames - 1``."""

    carrier = [feature for feature in features if feature.undefined_without_carrier]
    plain = [feature for feature in features if not feature.undefined_without_carrier]

    summary: dict[str, NDArray[np.float64]] = {}
    if carrier:
        # Column by column, as end_state always stored them: the order in which a window's
        # values are summed depends on it, and the recorded results were computed this way.
        carrier_values = np.asfortranarray(feature_columns(frames, carrier))
        carrier_windows = sliding_window_view(carrier_values, state_frames, axis=0)
        means = _mean_where_defined(carrier_windows, -1).T
        summary |= dict(zip((feature.name for feature in carrier), means, strict=True))

    if plain:
        plain_values = np.column_stack([feature.values(frames) for feature in plain])
        plain_windows = sliding_window_view(plain_values, state_frames, axis=0)
        means = plain_windows.mean(axis=-1).T
        summary |= dict(zip((feature.name for feature in plain), means, strict=True))

    trajectory = np.full((len(frames.times), len(features)), np.nan)
    first = min_frames - 1
    windows_before_first = first - (state_frames - 1)
    trajectory[first:] = np.column_stack(
        [summary[feature.name][windows_before_first:] for feature in features]
    )
    return trajectory


def _mean_where_defined(values: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    """The mean of the defined (not NaN) values along ``axis``; NaN where none is defined."""

    defined = ~np.isnan(values)
    counts = defined.sum(axis=axis)
    totals = np.where(defined, values, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        means: NDArray[np.float64] = totals / counts

    return means


def distance_from_spec(
    spec: DistanceSpec,
    possessing_teams: Mapping[SituationKey, str] | None = None,
    *,
    cache: bool = False,
    last_frames: int | None = None,
    table: FeatureTable | None = None,
) -> ComposedDistance:
    """The distance a spec describes: a ``StateDistance`` for an end state (``last_frames``
    must be None; the spec's ``EndState.frames`` says how many it averages), a
    ``FlaggedDtwDistance`` if it compares a flag, a ``DtwDistance`` otherwise. A DTW distance
    can read its features from a ``table`` (``feature_table``)."""

    if isinstance(spec.time, EndState):
        if last_frames is not None:
            raise ValueError(f"{spec.name} averages EndState.frames; it takes no last_frames")
        if table is not None:
            raise ValueError(f"{spec.name} is an end state, which reads no feature table")
        return StateDistance(spec, possessing_teams, cache=cache)

    if spec.flag is not None:
        return FlaggedDtwDistance(
            spec, possessing_teams, cache=cache, last_frames=last_frames, table=table
        )

    return DtwDistance(spec, possessing_teams, cache=cache, last_frames=last_frames, table=table)


def feature_table(
    spec: DistanceSpec,
    situations: Sequence[Situation],
    possessing_teams: Mapping[SituationKey, str] | None = None,
) -> FeatureTable:
    """The raw features of ``spec`` (and its flag's) for every situation, each checked as
    ``spec``'s distance checks it, for distances that share them (``distance_from_spec``'s
    ``table``)."""

    features = spec.features
    if spec.flag is not None and spec.flag.feature not in features:
        features = (*features, spec.flag.feature)

    distance = ComposedDistance(spec, possessing_teams)
    values = {}
    for situation in situations:
        frames, checked = distance.checked(situation, "a")
        values[situation_key(situation)] = carrier_first_columns(frames, features, checked)

    return FeatureTable(tuple(feature.name for feature in features), values)
