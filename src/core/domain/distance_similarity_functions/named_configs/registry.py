"""The named configs by name, in the order the evaluation reports them."""

from .ball import BALL
from .config_types import DistanceConfig
from .end_state import END_STATE
from .interaction import INTERACTION
from .multi_agent import MULTI_AGENT

NAMED_CONFIGS: dict[str, DistanceConfig] = {
    config["name"]: config for config in (BALL, MULTI_AGENT, INTERACTION, END_STATE)
}
