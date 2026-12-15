"""A ``DistanceSpec`` as JSON-shaped data (the form of a distance config file) and back.

A config names feature groups and features by name (``features.FEATURE_GROUPS``). Every key
but ``name`` and ``groups`` is optional and takes ``DistanceSpec``'s default. The keys:
``docs/methods/distance_specs.md``, "Config files".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, fields
from typing import get_args

from .composed import DistanceSpec, Dtw, EndState, FrameCost, FrameFlag, Tracking, WeightedGroup
from .features import FEATURE_GROUPS, Feature

DTW, END_STATE = "dtw", "end_state"
KEYS = (
    "name",
    "groups",
    "time",
    "band_frames",
    "state_frames",
    "frame_cost",
    "tracking",
    "scales",
    "undefined_values",
    "flag",
    "mirror_invariant",
    "max_carrier_distance_m",
    "velocity_lag_frames",
)
# DistanceSpec's defaults, by field.
DEFAULTS: dict[str, object] = {
    spec_field.name: spec_field.default
    for spec_field in fields(DistanceSpec)
    if spec_field.default is not MISSING
}
FEATURES_BY_NAME: dict[str, Feature] = {
    feature.name: feature for group in FEATURE_GROUPS.values() for feature in group.features
}


def spec_to_mapping(spec: DistanceSpec) -> dict[str, object]:
    """Every field of `spec`, as JSON-shaped data."""

    time: dict[str, object] = (
        {"time": DTW, "band_frames": spec.time.band_frames}
        if isinstance(spec.time, Dtw)
        else {"time": END_STATE, "state_frames": spec.time.frames}
    )

    flag = (
        None
        if spec.flag is None
        else {"feature": spec.flag.feature.name, "weight": spec.flag.weight}
    )

    return {
        "name": spec.name,
        "groups": {weighted.group.name: weighted.weight for weighted in spec.groups},
        **time,
        "frame_cost": spec.frame_cost,
        "tracking": spec.tracking,
        "scales": dict(spec.scales),
        "undefined_values": dict(spec.undefined_values),
        "flag": flag,
        "mirror_invariant": spec.mirror_invariant,
        "max_carrier_distance_m": spec.max_carrier_distance,
        "velocity_lag_frames": spec.velocity_lag_frames,
    }


def spec_from_mapping(mapping: Mapping[str, object]) -> DistanceSpec:
    """The spec a config describes; a ``ValueError`` naming what is wrong with it."""

    unknown = [key for key in mapping if key not in KEYS]
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; the keys are {list(KEYS)}")
    if "name" not in mapping or "groups" not in mapping:
        raise ValueError("a config needs a name and its groups")

    name = _text(mapping, "name")
    return DistanceSpec(
        name=name,
        groups=_groups(_numbers(mapping, "groups")),
        time=_time(mapping),
        frame_cost=_choice(mapping, "frame_cost", get_args(FrameCost), DEFAULTS["frame_cost"]),
        tracking=_choice(mapping, "tracking", get_args(Tracking), DEFAULTS["tracking"]),
        scales=_numbers(mapping, "scales") if "scales" in mapping else {},
        undefined_values=(
            _numbers(mapping, "undefined_values") if "undefined_values" in mapping else {}
        ),
        flag=_flag(mapping.get("flag")),
        mirror_invariant=_flag_value(
            mapping, "mirror_invariant", DEFAULTS["mirror_invariant"] is True
        ),
        max_carrier_distance=_number(
            mapping, "max_carrier_distance_m", _default_number("max_carrier_distance")
        ),
        velocity_lag_frames=_integer(
            mapping, "velocity_lag_frames", int(_default_number("velocity_lag_frames"))
        ),
    )


def _default_number(field_name: str) -> float:
    value = DEFAULTS[field_name]
    assert isinstance(value, int | float)
    return float(value)


def _groups(weights: Mapping[str, float]) -> tuple[WeightedGroup, ...]:
    unknown = [name for name in weights if name not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"unknown feature groups {unknown}; choose from {list(FEATURE_GROUPS)}")

    return tuple(WeightedGroup(FEATURE_GROUPS[name], weight) for name, weight in weights.items())


def _time(mapping: Mapping[str, object]) -> Dtw | EndState:
    kind = _choice(mapping, "time", (DTW, END_STATE), DTW)
    wrong = "state_frames" if kind == DTW else "band_frames"
    if wrong in mapping:
        raise ValueError(f"{wrong} does not apply to time {kind!r}")

    if kind == DTW:
        return Dtw(_integer(mapping, "band_frames", Dtw().band_frames))

    return EndState(_integer(mapping, "state_frames", EndState().frames))


def _flag(value: object) -> FrameFlag | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) - {"feature", "weight"}:
        raise ValueError(f"flag must be {{'feature': name, 'weight': number}}, got {value!r}")

    feature = _text(value, "feature")
    if feature not in FEATURES_BY_NAME:
        raise ValueError(f"unknown flag feature {feature!r}")

    return FrameFlag(FEATURES_BY_NAME[feature], _number(value, "weight", 0.0))


def _text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string, got {value!r}")

    return value


def _choice[T: str](
    mapping: Mapping[str, object], key: str, choices: tuple[T, ...], default: object
) -> T:
    value = mapping.get(key, default)
    for choice in choices:
        if value == choice:
            return choice
    raise ValueError(f"{key} must be one of {list(choices)}, got {value!r}")


def _number(mapping: Mapping[str, object], key: str, default: float) -> float:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be a number, got {value!r}")

    return float(value)


def _integer(mapping: Mapping[str, object], key: str, default: int) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer, got {value!r}")

    return value


def _flag_value(mapping: Mapping[str, object], key: str, default: bool) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, got {value!r}")

    return value


def _numbers(mapping: Mapping[str, object], key: str) -> dict[str, float]:
    value = mapping[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must map names to numbers, got {value!r}")

    return {str(name): _number(value, name, 0.0) for name in value}
