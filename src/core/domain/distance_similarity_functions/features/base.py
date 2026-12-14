"""A feature, one number per frame of a situation, and a group of features compared together."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from .frames import Frames


class Feature(ABC):
    """One number per frame of a situation, computed from its ``Frames``.

    ``scale`` is the physical range a distance divides it by, unless the distance sets its own.
    ``mirrored`` features change sign under a left-right reflection. A feature that is not
    ``always_defined`` is NaN in some frames (no ball carrier, or before a velocity's lag).
    """

    name: ClassVar[str]
    scale: ClassVar[float]
    mirrored: ClassVar[bool] = False
    always_defined: ClassVar[bool] = True

    @abstractmethod
    def values(self, frames: Frames) -> NDArray[np.float64]:
        """(T,): the feature in every frame, NaN where it is undefined."""


@dataclass(frozen=True)
class FeatureGroup:
    """Features a distance compares together, as one term of its frame cost."""

    name: str
    features: tuple[Feature, ...]

    @property
    def always_defined(self) -> bool:
        """Whether every feature of the group is defined in every frame."""

        return all(feature.always_defined for feature in self.features)

    def named(self, *names: str) -> tuple[Feature, ...]:
        """The group's features with these names, in that order; a ``KeyError`` for others."""

        by_name = {feature.name: feature for feature in self.features}
        missing = [name for name in names if name not in by_name]
        if missing:
            raise KeyError(f"{self.name} has no features {missing}")

        return tuple(by_name[name] for name in names)


def group_features(groups: Sequence[FeatureGroup]) -> tuple[Feature, ...]:
    """The groups' features, one after another."""

    return tuple(feature for group in groups for feature in group.features)


def feature_columns(frames: Frames, features: Sequence[Feature]) -> NDArray[np.float64]:
    """(T, len(features)): each feature's values, as a column, in order."""

    return np.column_stack([feature.values(frames) for feature in features])
