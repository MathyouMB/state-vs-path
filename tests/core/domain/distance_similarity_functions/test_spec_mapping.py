import json
from typing import Any

import pytest

from distance_similarity_functions import (
    DistanceSpec,
    Dtw,
    EndState,
    WeightedGroup,
    ball_spec,
    end_state_spec,
    interaction_spec,
    multi_agent_spec,
    spec_from_mapping,
    spec_to_mapping,
)
from distance_similarity_functions.features import BALL_MOTION, BALL_POSITION

NAMED_SPECS = [ball_spec(), multi_agent_spec(), interaction_spec(), end_state_spec()]


def config(**kwargs: Any) -> dict[str, Any]:
    return {"name": "mine", "groups": {"ball_position": 1}} | kwargs


@pytest.mark.parametrize("spec", NAMED_SPECS, ids=lambda spec: spec.name)
def test_every_named_spec_survives_a_json_round_trip(spec: DistanceSpec) -> None:
    text = json.dumps(spec_to_mapping(spec))

    back = spec_from_mapping(json.loads(text))

    assert back == spec


def test_a_name_and_groups_are_enough() -> None:
    spec = spec_from_mapping(config(groups={"ball_position": 2, "ball_motion": 0.5}))

    expected = DistanceSpec(
        "mine", (WeightedGroup(BALL_POSITION, 2.0), WeightedGroup(BALL_MOTION, 0.5))
    )
    assert spec == expected


def test_time_takes_its_own_frames() -> None:
    dtw = spec_from_mapping(config(band_frames=3))

    end_state = spec_from_mapping(config(time="end_state", state_frames=25))

    assert (dtw.time, end_state.time) == (Dtw(3), EndState(25))


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        (config(colour="red"), "unknown config keys"),
        ({"name": "mine"}, "needs a name and its groups"),
        (config(groups={"ball_place": 1}), "unknown feature groups"),
        (config(groups={"ball_position": "heavy"}), "must be a number"),
        (config(time="end_state", band_frames=3), "band_frames does not apply"),
        (config(time="lockstep"), "time must be one of"),
        (config(frame_cost="cosine"), "frame_cost must be one of"),
        (config(band_frames=2.5), "band_frames must be an integer"),
        (config(mirror_invariant=False), "unknown config keys"),
        (config(velocity_lag_frames=3), "unknown config keys"),
        (config(flag={"feature": "carrier_flag", "weight": 1}), "unknown flag feature"),
        (config(flag={"feature": "carrier_assigned", "colour": 1}), "flag must be"),
        (config(name=""), "name must be a non-empty string"),
    ],
)
def test_a_bad_config_is_rejected_with_what_is_wrong(mapping: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        spec_from_mapping(mapping)


def test_a_bool_is_not_a_weight() -> None:
    with pytest.raises(ValueError, match="must be a number"):
        spec_from_mapping(config(groups={"ball_position": True}))


def test_a_spec_with_a_setting_no_config_can_say_cannot_be_written_as_one() -> None:
    plain = multi_agent_spec(mirror_invariant=False)

    with pytest.raises(ValueError, match="can only be set in code"):
        spec_to_mapping(plain)
