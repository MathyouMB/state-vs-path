"""The shape of a distance config (``docs/methods/distance_specs.md``, "Config files"), as types.

Each type is the JSON object it describes, so a config built from them is the config itself, and
``spec_from_mapping`` reads it as it reads a config file.
"""

from typing import Literal, NotRequired, TypedDict

from distance_similarity_functions.composed import FrameCost


class FeatureSettings(TypedDict):
    """What a feature is divided by, and for an end state's carrier feature, its ``fill``."""

    scale: float
    fill: NotRequired[float]


class GroupConfig(TypedDict):
    """A feature group, its weight, and the settings of every one of its features."""

    group: str
    weight: float
    features: dict[str, FeatureSettings]


class DtwTime(TypedDict):
    """Compare the frames along a DTW path within ``band_frames``, every frame or the last
    ``last_frames``; with ``feature_frames``, the features are computed from only the last
    ``feature_frames`` frames."""

    kind: Literal["dtw"]
    band_frames: int
    last_frames: int | None
    feature_frames: NotRequired[int]


class EndStateTime(TypedDict):
    """Compare one state, each feature averaged over the last ``state_frames``."""

    kind: Literal["end_state"]
    state_frames: int


class DistanceConfig(TypedDict):
    """A distance config: its name, how it compares in time, its frame cost and its groups."""

    name: str
    time: DtwTime | EndStateTime
    frame_cost: FrameCost
    groups: list[GroupConfig]
