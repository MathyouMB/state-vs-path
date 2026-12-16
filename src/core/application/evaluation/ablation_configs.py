"""The configurations E4 evaluates (``experiments/e4/PROTOCOL.md``): one distance config per
feature composition and temporal configuration, the standalone, additive and removal trials
of E4a and E4b, and the benchmark of E4d."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from distance_similarity_functions import (
    FEATURE_GROUPS,
    DistanceSpec,
    Dtw,
    WeightedGroup,
    spec_from_mapping,
    spec_to_mapping,
)

from .feature_taxonomy import (
    BALL_ONLY,
    CATEGORIES,
    ORIGINAL_MULTI_AGENT,
    TEMPORAL_CLASSES,
    TEMPORAL_CONFIGURATIONS,
    Comparison,
    TemporalConfiguration,
    ordered,
)

EQUAL_WEIGHT = 1.0
DIGEST_CHARACTERS = 12

Mode = Literal["standalone", "additive", "removal"]
MODES: tuple[Mode, ...] = ("standalone", "additive", "removal")

# What a trial is about: a tactical category (E4a) or one feature group (E4b).
Level = Literal["category", "group"]


@dataclass(frozen=True)
class AblationConfig:
    """One feature composition compared one way: the unit E4 evaluates, caches and records.

    Configurations of ``current_state`` and ``history_state`` compare the same way, so the same
    groups under either are one config."""

    comparison: Comparison
    last_frames: int | None
    band_frames: int
    groups: tuple[str, ...]

    @property
    def key(self) -> str:
        """A stable identifier: the comparison and a digest of the groups."""

        digest = hashlib.sha256("+".join(self.groups).encode()).hexdigest()
        return f"{self.comparison}_{digest[:DIGEST_CHARACTERS]}"

    @property
    def feature_count(self) -> int:
        return sum(len(FEATURE_GROUPS[group].features) for group in self.groups)

    def mapping(self) -> dict[str, object]:
        """The distance config, in the form of ``stratalign spec``: weighted RMS frame cost,
        every group at weight 1 and every feature at its own physical scale."""

        spec = DistanceSpec(
            name=self.key,
            groups=tuple(
                WeightedGroup(FEATURE_GROUPS[group], EQUAL_WEIGHT) for group in self.groups
            ),
            time=Dtw(self.band_frames, self.last_frames),
            frame_cost="weighted_rms",
        )
        return spec_to_mapping(spec)

    def spec(self) -> DistanceSpec:
        """The spec its config describes, read back as ``stratalign evaluate`` reads it; a
        ``ValueError`` for a composition no config can describe (the carrier flag alone)."""

        return spec_from_mapping(self.mapping())


def ablation_config(groups: Sequence[str], configuration: TemporalConfiguration) -> AblationConfig:
    """The config comparing ``groups`` under ``configuration``; a ``ValueError`` naming any
    group the configuration may not compare."""

    chosen = ordered(groups)
    if not chosen:
        raise ValueError("a configuration needs at least one feature group")

    ineligible = [group for group in chosen if group not in configuration.eligible_groups]
    if ineligible:
        raise ValueError(f"{configuration.name} may not compare {ineligible}")

    return AblationConfig(
        configuration.comparison, configuration.last_frames, configuration.band_frames, chosen
    )


@dataclass(frozen=True)
class Trial:
    """One planned evaluation of E4a or E4b: a subject (a category or a group) in one mode,
    under one temporal configuration. ``config`` is None when the subject is ineligible
    there."""

    configuration: str
    level: Level
    subject: str
    mode: Mode
    config: AblationConfig | None

    @property
    def reference(self) -> tuple[str, ...] | None:
        """The groups of the configuration its contribution is measured against: ball-only
        for an additive trial, the full eligible representation for a removal one, none for
        a standalone one."""

        if self.mode == "additive":
            return BALL_ONLY
        if self.mode == "removal":
            return TEMPORAL_CONFIGURATIONS[self.configuration].eligible_groups
        return None


def subject_trials(
    configuration: TemporalConfiguration, level: Level, subject: str, groups: Sequence[str]
) -> list[Trial]:
    """The standalone, additive and removal trials of one subject whose groups are
    ``groups``; all three without a config if none of them is eligible."""

    eligible = configuration.eligible(groups)
    if not eligible:
        return [Trial(configuration.name, level, subject, mode, None) for mode in MODES]

    full = configuration.eligible_groups
    compositions: dict[Mode, tuple[str, ...]] = {
        "standalone": eligible,
        "additive": ordered([*BALL_ONLY, *eligible]),
        "removal": tuple(group for group in full if group not in eligible),
    }

    return [
        Trial(
            configuration.name,
            level,
            subject,
            mode,
            ablation_config(compositions[mode], configuration),
        )
        for mode in MODES
    ]


def category_trials(configuration: TemporalConfiguration) -> list[Trial]:
    """E4a: every category's three trials under ``configuration``."""

    return [
        trial
        for category, groups in CATEGORIES.items()
        for trial in subject_trials(configuration, "category", category, groups)
    ]


def group_trials(configuration: TemporalConfiguration) -> list[Trial]:
    """E4b: every feature group's three trials under ``configuration``."""

    return [
        trial
        for groups in CATEGORIES.values()
        for group in groups
        for trial in subject_trials(configuration, "group", group, (group,))
    ]


def reference_configs(configuration: TemporalConfiguration) -> dict[str, AblationConfig]:
    """The references within ``configuration``: ball-only, the original multi-agent
    composition and the full eligible representation."""

    return {
        "ball_only": ablation_config(BALL_ONLY, configuration),
        "original_multi_agent": ablation_config(ORIGINAL_MULTI_AGENT, configuration),
        "full": ablation_config(configuration.eligible_groups, configuration),
    }


def unique_configs(configs: Sequence[AblationConfig]) -> list[AblationConfig]:
    """``configs`` once each, in their first order."""

    first: dict[str, AblationConfig] = {}
    for config in configs:
        first.setdefault(config.key, config)

    return list(first.values())


# E4d's tables: A (end to end), B (the same composition by last frame and by trajectory)
# and C (what the historical summaries add).
BenchmarkTable = Literal["A", "B", "C"]


@dataclass(frozen=True)
class BenchmarkEntry:
    """One row of an E4d table: a built-in method (``method``) or a frozen config."""

    table: BenchmarkTable
    label: str
    temporal: str
    method: str | None = None
    config: AblationConfig | None = None


def historical_groups(groups: Sequence[str]) -> tuple[str, ...]:
    """The historical summary groups among ``groups``."""

    return tuple(group for group in groups if TEMPORAL_CLASSES[group] == "historical_summary")


def benchmark_entries(selected: dict[str, tuple[str, ...]]) -> list[BenchmarkEntry]:
    """Every E4d row, given each temporal configuration's selected groups (``selected``, by
    configuration name)."""

    return [
        *end_to_end_entries(selected),
        *by_comparison_entries(selected),
        *history_entries(selected),
    ]


def end_to_end_entries(selected: dict[str, tuple[str, ...]]) -> list[BenchmarkEntry]:
    """Table A: the built-in baselines, the original multi-agent composition in its E1
    setting, and each temporal configuration's full and selected representations."""

    trajectory = TEMPORAL_CONFIGURATIONS["trajectory"]
    entries = [
        BenchmarkEntry("A", "original_ball_only", "native", method="ball"),
        BenchmarkEntry("A", "play2vec", "native", method="play2vec"),
        BenchmarkEntry(
            "A",
            "original_multi_agent",
            "trajectory",
            config=ablation_config(ORIGINAL_MULTI_AGENT, trajectory),
        ),
    ]

    for kind in ("full", "selected"):
        for name, configuration in TEMPORAL_CONFIGURATIONS.items():
            groups = configuration.eligible_groups if kind == "full" else selected[name]
            config = ablation_config(groups, configuration)
            entries.append(BenchmarkEntry("A", f"{kind}_{name}", name, config=config))

    return entries


def by_comparison_entries(selected: dict[str, tuple[str, ...]]) -> list[BenchmarkEntry]:
    """Table B: each composition compared at the last frame and along the trajectory."""

    history, trajectory = (
        TEMPORAL_CONFIGURATIONS["history_state"],
        TEMPORAL_CONFIGURATIONS["trajectory"],
    )
    compositions = {
        "ball_only": BALL_ONLY,
        "original_multi_agent": ORIGINAL_MULTI_AGENT,
        **{f"selected_{name}": groups for name, groups in selected.items()},
    }

    entries = []
    for label, groups in compositions.items():
        last_frame = ablation_config(groups, history)
        along = ablation_config(groups, trajectory)
        entries.append(
            BenchmarkEntry("B", f"{label}@last_frame", "history_state", config=last_frame)
        )
        entries.append(BenchmarkEntry("B", f"{label}@trajectory", "trajectory", config=along))

    return entries


def history_entries(selected: dict[str, tuple[str, ...]]) -> list[BenchmarkEntry]:
    """Table C: the current-state selection with and without every historical summary, and
    the history-augmented selection with and without its own."""

    current, history = (
        TEMPORAL_CONFIGURATIONS["current_state"],
        TEMPORAL_CONFIGURATIONS["history_state"],
    )
    current_selected, history_selected = selected["current_state"], selected["history_state"]
    every_summary = historical_groups(history.eligible_groups)
    own_summaries = historical_groups(history_selected)
    without_own = [group for group in history_selected if group not in own_summaries]

    rows = {
        "selected_current_state": ("current_state", ablation_config(current_selected, current)),
        "selected_current_state+historical": (
            "history_state",
            ablation_config([*current_selected, *every_summary], history),
        ),
        "selected_history_state": ("history_state", ablation_config(history_selected, history)),
        "selected_history_state-historical": (
            "history_state",
            ablation_config(without_own, history),
        ),
    }
    return [
        BenchmarkEntry("C", label, temporal, config=config)
        for label, (temporal, config) in rows.items()
    ]
