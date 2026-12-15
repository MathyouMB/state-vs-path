import json

import pytest

from distance_similarity_functions import NAMED_CONFIGS
from distance_similarity_functions.features import FEATURE_GROUPS
from distance_similarity_functions.named_configs import MULTI_AGENT, DistanceConfig

CONFIGS = list(NAMED_CONFIGS.values())


def test_the_configs_are_named_by_their_own_names_in_report_order() -> None:
    names = [config["name"] for config in CONFIGS]

    assert list(NAMED_CONFIGS) == names == ["ball", "multi_agent", "interaction", "end_state"]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config["name"])
def test_every_config_is_the_json_it_describes(config: DistanceConfig) -> None:
    back = json.loads(json.dumps(config))

    assert back == config


def test_multi_agent_divides_each_feature_by_its_own_physical_scale() -> None:
    own_scales = {
        feature.name: feature.scale
        for group in MULTI_AGENT["groups"]
        for feature in FEATURE_GROUPS[group["group"]].features
    }

    scales = {
        name: settings["scale"]
        for group in MULTI_AGENT["groups"]
        for name, settings in group["features"].items()
    }

    assert scales == own_scales
