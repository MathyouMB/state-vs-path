"""The named distances' configs, as typed objects whose values are named constants."""

from .ball import BALL
from .config_types import DistanceConfig, DtwTime, EndStateTime, FeatureSettings, GroupConfig
from .end_state import END_STATE
from .interaction import INTERACTION
from .multi_agent import MULTI_AGENT
from .registry import NAMED_CONFIGS

__all__ = [
    "BALL",
    "END_STATE",
    "INTERACTION",
    "MULTI_AGENT",
    "NAMED_CONFIGS",
    "DistanceConfig",
    "DtwTime",
    "EndStateTime",
    "FeatureSettings",
    "GroupConfig",
]
