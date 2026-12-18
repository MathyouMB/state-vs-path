"""The feature groups of E4 (``experiments/e4/e4-no-a-correction/PROTOCOL.md``): their tactical
categories, the observations each needs, and the three temporal configurations that compare
them, with the strict single-frame state of its correction
(``experiments/e4/e4-a-correction/PROTOCOL.md``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from distance_similarity_functions import DEFAULT_WINDOW_FRAMES, FEATURE_GROUPS

# The eight tactical categories, in the order the results list them, each with its groups.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "ball_positioning": ("ball_position", "pitch_context", "byline"),
    "ball_dynamics": ("ball_motion",),
    "historical_context": (
        "ball_start",
        "ball_progress",
        "ball_peak_speed",
        "ball_motion_over_1s",
        "team_motion_over_1s",
    ),
    "team_shape": ("team_centroids", "team_compactness", "team_extent"),
    "team_dynamics": ("team_motion", "player_speed"),
    "tactical_positioning": (
        "attacking_line",
        "defensive_line",
        "offside_line",
        "relative_lines",
        "box_presence",
    ),
    "local_interactions": (
        "around_ball_context",
        "carrier_motion",
        "carrier_status",
        "closing_speed",
        "defensive_pressure",
        "nearest_defender_position",
        "nearest_defenders",
        "offensive_support",
    ),
    "space_and_opportunities": ("passing_lanes", "space_control"),
}

# Every group, category by category: the canonical order of a configuration's groups.
GROUP_ORDER: tuple[str, ...] = tuple(group for groups in CATEGORIES.values() for group in groups)

# What a group needs observed: one frame (instantaneous), the frames of the velocity lag
# before it (current motion), or the situation so far (historical summary).
TemporalClass = Literal["instantaneous", "current_motion", "historical_summary"]

TEMPORAL_CLASSES: dict[str, TemporalClass] = {
    **dict.fromkeys(
        (
            "ball_position",
            "pitch_context",
            "byline",
            "team_centroids",
            "team_compactness",
            "team_extent",
            "attacking_line",
            "defensive_line",
            "offside_line",
            "relative_lines",
            "box_presence",
            "around_ball_context",
            "carrier_status",
            "defensive_pressure",
            "nearest_defender_position",
            "nearest_defenders",
            "offensive_support",
            "passing_lanes",
            "space_control",
        ),
        "instantaneous",
    ),
    **dict.fromkeys(
        ("ball_motion", "team_motion", "player_speed", "carrier_motion", "closing_speed"),
        "current_motion",
    ),
    **dict.fromkeys(
        (
            "ball_start",
            "ball_progress",
            "ball_peak_speed",
            "ball_motion_over_1s",
            "team_motion_over_1s",
        ),
        "historical_summary",
    ),
}

BALL_ONLY = ("ball_position",)

# The feature composition of E1's ball and team shape distance (the original multi-agent).
ORIGINAL_MULTI_AGENT = ("ball_position", "team_centroids", "team_compactness", "team_extent")

# How a configuration compares two situations: their last frame only, with features computed
# from the whole situation; their last frame, with features computed from that frame alone; or
# every frame along a DTW path.
Comparison = Literal["last_frame", "final_frame", "trajectory"]

LAST_FRAME = 1


@dataclass(frozen=True)
class TemporalConfiguration:
    """How E4 compares situations under one temporal representation, and which groups it
    may use. ``last_frames`` None compares every frame; ``band_frames`` 0 is no DTW;
    ``feature_frames`` None computes the features from every frame, a number from only the
    last ones (``Dtw.feature_frames``)."""

    name: str
    comparison: Comparison
    last_frames: int | None
    band_frames: int
    eligible_classes: tuple[TemporalClass, ...]
    feature_frames: int | None = None

    @property
    def eligible_groups(self) -> tuple[str, ...]:
        """The groups this configuration may compare, in ``GROUP_ORDER``."""

        return tuple(
            group for group in GROUP_ORDER if TEMPORAL_CLASSES[group] in self.eligible_classes
        )

    def eligible(self, groups: Sequence[str]) -> tuple[str, ...]:
        """``groups`` without those this configuration may not compare."""

        return tuple(group for group in groups if group in self.eligible_groups)


CURRENT_STATE = TemporalConfiguration(
    "current_state", "last_frame", LAST_FRAME, 0, ("instantaneous", "current_motion")
)
HISTORY_STATE = TemporalConfiguration(
    "history_state",
    "last_frame",
    LAST_FRAME,
    0,
    ("instantaneous", "current_motion", "historical_summary"),
)
TRAJECTORY = TemporalConfiguration(
    "trajectory",
    "trajectory",
    None,
    DEFAULT_WINDOW_FRAMES,
    ("instantaneous", "current_motion", "historical_summary"),
)

TEMPORAL_CONFIGURATIONS: dict[str, TemporalConfiguration] = {
    configuration.name: configuration
    for configuration in (CURRENT_STATE, HISTORY_STATE, TRAJECTORY)
}

# The correction of A: only what one frame shows, every feature computed from the final frame
# alone, so that no earlier frame can change it (``experiments/e4/e4-a-correction/PROTOCOL.md``).
INSTANTANEOUS_STATE = TemporalConfiguration(
    "instantaneous_state",
    "final_frame",
    LAST_FRAME,
    0,
    ("instantaneous",),
    feature_frames=LAST_FRAME,
)

# E4's configurations and its correction's, by name.
ALL_CONFIGURATIONS: dict[str, TemporalConfiguration] = {
    **TEMPORAL_CONFIGURATIONS,
    INSTANTANEOUS_STATE.name: INSTANTANEOUS_STATE,
}


def check_taxonomy() -> None:
    """A ``ValueError`` unless every feature group is in exactly one category and has one
    temporal class, and the categories name no other groups."""

    listed = [group for groups in CATEGORIES.values() for group in groups]
    duplicated = sorted({group for group in listed if listed.count(group) > 1})
    missing = sorted(set(FEATURE_GROUPS) - set(listed))
    unknown = sorted(set(listed) - set(FEATURE_GROUPS))
    unclassified = sorted(set(FEATURE_GROUPS) ^ set(TEMPORAL_CLASSES))

    if duplicated or missing or unknown or unclassified:
        raise ValueError(
            f"taxonomy: duplicated {duplicated}, missing {missing}, unknown {unknown}, "
            f"without a temporal class {unclassified}"
        )


def category_of(group: str) -> str:
    """The tactical category of ``group``."""

    for category, groups in CATEGORIES.items():
        if group in groups:
            return category
    raise KeyError(f"{group!r} is in no category")


def ordered(groups: Sequence[str]) -> tuple[str, ...]:
    """``groups`` once each, in ``GROUP_ORDER``."""

    unknown = sorted(set(groups) - set(GROUP_ORDER))
    if unknown:
        raise ValueError(f"unknown feature groups {unknown}")

    return tuple(group for group in GROUP_ORDER if group in groups)
