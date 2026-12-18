"""A ``DistanceSpec`` as JSON-shaped data (the form of a distance config file) and back.

Every config has the same four keys, all required, and writes every value out: ``name``,
``time``, ``frame_cost`` and ``groups``, where each group lists every one of its features with
its scale. The format: ``docs/methods/distance_specs.md``, "Config files".

Mirror invariance, the carrier distance and the velocity lag are not keys: every config uses
``DistanceSpec``'s defaults (``CONSTANT_FIELDS``). Whether a distance needs player tracking
follows from its groups. Along a DTW path, the ``carrier_status`` group (at its own scale) is
compared as a flag: frames whose carrier status differs add the group's weight to the cost, the
same arithmetic as the group, with the status kept as a flag rather than a feature column. A spec
that compares that flag is written back as the group.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, fields
from typing import get_args

from .composed import DistanceSpec, Dtw, EndState, FrameCost, FrameFlag, WeightedGroup
from .features import CARRIER_STATUS, FEATURE_GROUPS, Feature, FeatureGroup

DTW, END_STATE = "dtw", "end_state"
CARRIER_FLAG = CARRIER_STATUS.features[0]
KEYS = ("name", "time", "frame_cost", "groups")
TIME_KEYS = {DTW: ("kind", "band_frames", "last_frames"), END_STATE: ("kind", "state_frames")}
# Time keys a config may leave out, for their default: a config written before they existed
# reads as it did, and one that keeps the default is written without them.
OPTIONAL_TIME_KEYS = {DTW: ("feature_frames",), END_STATE: ()}
GROUP_KEYS = ("group", "weight", "features")
FRAME_COSTS: tuple[FrameCost, ...] = get_args(FrameCost)
# The spec fields a config cannot set: every config has DistanceSpec's defaults for them.
CONSTANT_FIELDS = ("mirror_invariant", "max_carrier_distance", "velocity_lag_frames")
DEFAULTS: dict[str, object] = {
    spec_field.name: spec_field.default
    for spec_field in fields(DistanceSpec)
    if spec_field.default is not MISSING
}


def spec_to_mapping(spec: DistanceSpec) -> dict[str, object]:
    """`spec` as a config; a ``ValueError`` if it sets one of ``CONSTANT_FIELDS`` or compares a
    flag other than the carrier's, which no config can say."""

    changed = [name for name in CONSTANT_FIELDS if getattr(spec, name) != DEFAULTS[name]]
    if changed:
        raise ValueError(f"{spec.name}: {changed} can only be set in code, not in a config")

    groups = list(spec.groups)
    if spec.flag is not None:
        compared = [weighted.group for weighted in spec.groups]
        if spec.flag.feature not in CARRIER_STATUS.features or CARRIER_STATUS in compared:
            raise ValueError(f"{spec.name}: only the carrier flag can be written as a group")
        groups.append(WeightedGroup(CARRIER_STATUS, spec.flag.weight))

    scales = dict(zip(spec.feature_names, spec.feature_scales, strict=True))
    if spec.flag is not None:
        scales[spec.flag.feature.name] = spec.flag.feature.scale

    return {
        "name": spec.name,
        "time": _time_mapping(spec.time),
        "frame_cost": spec.frame_cost,
        "groups": [_group_mapping(weighted, scales, spec.undefined_values) for weighted in groups],
    }


def _time_mapping(time: Dtw | EndState) -> dict[str, object]:
    if not isinstance(time, Dtw):
        return {"kind": END_STATE, "state_frames": time.frames}

    mapping: dict[str, object] = {
        "kind": DTW,
        "band_frames": time.band_frames,
        "last_frames": time.last_frames,
    }
    if time.feature_frames is not None:
        mapping["feature_frames"] = time.feature_frames

    return mapping


def _group_mapping(
    weighted: WeightedGroup, scales: Mapping[str, float], fills: Mapping[str, float]
) -> dict[str, object]:
    features: dict[str, dict[str, float]] = {}
    for feature in weighted.group.features:
        features[feature.name] = {"scale": float(scales[feature.name])}
        if feature.name in fills:
            features[feature.name]["fill"] = float(fills[feature.name])

    return {"group": weighted.group.name, "weight": weighted.weight, "features": features}


def spec_from_mapping(mapping: Mapping[str, object]) -> DistanceSpec:
    """The spec a config describes; a ``ValueError`` naming what is wrong with it."""

    _check_keys(mapping, KEYS, "a config")
    time = _time(_mapping(mapping, "time"))
    groups = mapping["groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"groups must be a list of groups, got {groups!r}")

    weighted, scales, fills = [], {}, {}
    for entry in groups:
        group, weight, features = _group(entry)
        weighted.append(WeightedGroup(group, weight))
        for feature in group.features:
            settings = features[feature.name]
            fill = _fill(feature, settings, time)
            scales[feature.name] = _number(settings, "scale")
            if fill is not None:
                fills[feature.name] = fill

    flag = None
    carrier = [entry for entry in weighted if entry.group is CARRIER_STATUS]
    if isinstance(time, Dtw) and carrier and scales[CARRIER_FLAG.name] == CARRIER_FLAG.scale:
        weighted.remove(carrier[0])
        scales.pop(CARRIER_FLAG.name)
        flag = FrameFlag(CARRIER_FLAG, carrier[0].weight)

    return DistanceSpec(
        name=_text(mapping, "name"),
        groups=tuple(weighted),
        time=time,
        frame_cost=_frame_cost(mapping["frame_cost"]),
        scales=scales,
        undefined_values=fills,
        flag=flag,
    )


def _check_keys(
    mapping: Mapping[str, object],
    keys: tuple[str, ...],
    what: str,
    optional: tuple[str, ...] = (),
) -> None:
    unknown = [key for key in mapping if key not in keys and key not in optional]
    missing = [key for key in keys if key not in mapping]
    if unknown or missing:
        raise ValueError(f"{what} has keys {list(keys)}; unknown {unknown}, missing {missing}")


def _time(mapping: Mapping[str, object]) -> Dtw | EndState:
    kind = mapping.get("kind")
    if kind not in TIME_KEYS:
        raise ValueError(f"time kind must be one of {list(TIME_KEYS)}, got {kind!r}")

    _check_keys(mapping, TIME_KEYS[str(kind)], f"time {kind!r}", OPTIONAL_TIME_KEYS[str(kind)])
    if kind == DTW:
        last_frames = mapping["last_frames"]
        feature_frames = mapping.get("feature_frames")
        return Dtw(
            _integer(mapping, "band_frames"),
            None if last_frames is None else _integer(mapping, "last_frames"),
            None if feature_frames is None else _integer(mapping, "feature_frames"),
        )

    return EndState(_integer(mapping, "state_frames"))


def _group(entry: object) -> tuple[FeatureGroup, float, dict[str, Mapping[str, object]]]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"a group must be an object, got {entry!r}")

    _check_keys(entry, GROUP_KEYS, "a group")
    name = _text(entry, "group")
    if name not in FEATURE_GROUPS:
        raise ValueError(f"unknown feature group {name!r}; choose from {list(FEATURE_GROUPS)}")

    group = FEATURE_GROUPS[name]
    features = _mapping(entry, "features")
    expected = [feature.name for feature in group.features]
    if sorted(features) != sorted(expected):
        raise ValueError(f"{name} must list exactly its features {expected}, got {list(features)}")

    settings_by_feature: dict[str, Mapping[str, object]] = {}
    for feature_name, settings in features.items():
        if not isinstance(settings, Mapping):
            raise ValueError(f"{feature_name} must be an object, got {settings!r}")
        settings_by_feature[feature_name] = settings

    return group, _number(entry, "weight"), settings_by_feature


def _fill(feature: Feature, settings: Mapping[str, object], time: Dtw | EndState) -> float | None:
    """The value an end state gives `feature` when it is undefined; None under DTW, where an
    undefined group is left out of the frame cost instead."""

    needs_fill = isinstance(time, EndState) and feature.undefined_without_carrier
    keys = ("scale", "fill") if needs_fill else ("scale",)
    _check_keys(settings, keys, feature.name)
    return _number(settings, "fill") if needs_fill else None


def _frame_cost(value: object) -> FrameCost:
    for frame_cost in FRAME_COSTS:
        if value == frame_cost:
            return frame_cost
    raise ValueError(f"frame_cost must be one of {list(FRAME_COSTS)}, got {value!r}")


def _mapping(mapping: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = mapping[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object, got {value!r}")
    return value


def _text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string, got {value!r}")
    return value


def _number(mapping: Mapping[str, object], key: str) -> float:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def _integer(mapping: Mapping[str, object], key: str) -> int:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value
