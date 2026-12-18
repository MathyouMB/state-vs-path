import copy
import json
from typing import Any

import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    DistanceSpec,
    Dtw,
    EndState,
    spec_from_mapping,
    spec_to_mapping,
    spec_with,
)

SPECS = list(NAMED_SPECS.values())
BALL_GROUP = {
    "group": "ball_position",
    "weight": 1,
    "features": {"ball_x": {"scale": 105}, "ball_y": {"scale": 68}},
}


def config(**kwargs: Any) -> dict[str, Any]:
    base = {
        "name": "mine",
        "time": {"kind": "dtw", "band_frames": 10, "last_frames": None},
        "frame_cost": "weighted_rms",
        "groups": [copy.deepcopy(BALL_GROUP)],
    }
    return base | kwargs


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
def test_every_named_spec_writes_the_same_config_after_a_json_round_trip(
    spec: DistanceSpec,
) -> None:
    written = spec_to_mapping(spec)

    back = spec_from_mapping(json.loads(json.dumps(written)))

    assert spec_to_mapping(back) == written


def test_every_config_has_the_same_four_keys() -> None:
    keys = {tuple(spec_to_mapping(spec)) for spec in SPECS}

    assert keys == {("name", "time", "frame_cost", "groups")}


def test_every_feature_is_written_with_its_scale() -> None:
    written = spec_to_mapping(NAMED_SPECS["multi_agent"])

    ball = written["groups"][0]

    assert ball == {
        "group": "ball_position",
        "weight": 1.0,
        "features": {"ball_x": {"scale": 105.0}, "ball_y": {"scale": 68.0}},
    }


def test_the_carrier_flag_is_written_as_the_carrier_status_group() -> None:
    flagged = spec_with(NAMED_SPECS["interaction"], weights={"carrier_status": 0.5})

    written = spec_to_mapping(flagged)

    assert written["groups"][-1] == {
        "group": "carrier_status",
        "weight": 0.5,
        "features": {"carrier_assigned": {"scale": 1.0}},
    }


def test_an_end_state_fills_its_carrier_features() -> None:
    written = spec_to_mapping(NAMED_SPECS["end_state"])

    pressure = next(group for group in written["groups"] if group["group"] == "defensive_pressure")

    assert pressure["features"] == {"pressure": {"scale": 5.1, "fill": 7.5}}


def test_a_config_reads_every_value_it_writes() -> None:
    mapping = config(time={"kind": "dtw", "band_frames": 0, "last_frames": 25})

    spec = spec_from_mapping(mapping)

    assert spec.time == Dtw(0, 25)
    assert list(spec.feature_scales) == [105.0, 68.0]
    assert spec.tracking == "ball"


def test_a_config_can_compute_its_features_from_its_last_frames_alone() -> None:
    time = {"kind": "dtw", "band_frames": 0, "last_frames": 1, "feature_frames": 1}

    spec = spec_from_mapping(config(time=time))

    assert spec.time == Dtw(0, 1, 1)
    assert spec_to_mapping(spec)["time"] == time


def test_a_config_without_feature_frames_computes_from_every_frame_and_says_nothing() -> None:
    spec = spec_from_mapping(config())

    written = spec_to_mapping(spec)

    assert spec.time == Dtw(10, None, None)
    assert written["time"] == {"kind": "dtw", "band_frames": 10, "last_frames": None}


def test_an_end_state_takes_its_frames() -> None:
    spec = spec_from_mapping(config(time={"kind": "end_state", "state_frames": 25}))

    assert spec.time == EndState(25)


def with_ball(**changes: Any) -> dict[str, Any]:
    return config(groups=[copy.deepcopy(BALL_GROUP) | changes])


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        (config(colour="red"), "unknown \\['colour'\\]"),
        ({"name": "mine", "groups": []}, "missing \\['time', 'frame_cost'\\]"),
        (config(groups=[]), "groups must be a list of groups"),
        (with_ball(group="ball_place"), "unknown feature group 'ball_place'"),
        (with_ball(weight="heavy"), "weight must be a number"),
        (with_ball(weight=True), "weight must be a number"),
        (with_ball(features={"ball_x": {"scale": 105}}), "must list exactly its features"),
        (with_ball(features={"ball_x": {"scale": 1}, "ball_y": {}}), "missing \\['scale'\\]"),
        (
            with_ball(features={"ball_x": {"scale": 1, "fill": 0}, "ball_y": {"scale": 1}}),
            "unknown \\['fill'\\]",
        ),
        (config(time={"kind": "lockstep"}), "time kind must be one of"),
        (config(time={"kind": "end_state", "band_frames": 3}), "unknown \\['band_frames'\\]"),
        (config(time={"kind": "dtw", "band_frames": 2.5, "last_frames": None}), "integer"),
        (
            config(
                time={"kind": "dtw", "band_frames": 0, "last_frames": None, "feature_frames": 1}
            ),
            "must cover the last_frames compared",
        ),
        (config(time={"kind": "end_state", "state_frames": 5, "feature_frames": 1}), "unknown"),
        (config(frame_cost="cosine"), "frame_cost must be one of"),
        (config(name=""), "name must be a non-empty string"),
    ],
)
def test_a_bad_config_is_rejected_with_what_is_wrong(mapping: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        spec_from_mapping(mapping)


def test_an_end_state_needs_a_fill_for_each_carrier_feature() -> None:
    written = spec_to_mapping(NAMED_SPECS["end_state"])
    pressure = next(group for group in written["groups"] if group["group"] == "defensive_pressure")
    pressure["features"]["pressure"].pop("fill")

    with pytest.raises(ValueError, match="pressure has keys \\['scale', 'fill'\\]"):
        spec_from_mapping(written)


def test_a_spec_with_a_setting_no_config_can_say_cannot_be_written_as_one() -> None:
    plain = spec_with(NAMED_SPECS["multi_agent"], mirror_invariant=False)

    with pytest.raises(ValueError, match="can only be set in code"):
        spec_to_mapping(plain)
