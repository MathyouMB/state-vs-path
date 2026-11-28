"""Left-right mirror invariance: a situation and its reflection across the pitch's long axis
(y -> -y) are the same situation to every distance (docs/decisions.md, D29).

A distance compares the query, and its mirror image, with each candidate and keeps the smaller
value. Its ``mirror_columns`` name the per-frame feature columns that change sign under the
reflection; every other column is unchanged by it. Why taking the smaller value is exact, and
keeps the lower bounds valid: ``docs/methods/mirror_invariance.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import mirrored


def mirrored_features(
    features: NDArray[np.float64], mirror_columns: Sequence[int]
) -> NDArray[np.float64]:
    """A copy of (T, F) or (T, F, B) per-frame features with ``mirror_columns`` negated."""

    out = np.array(features, dtype=np.float64, copy=True)
    out[:, list(mirror_columns)] = -out[:, list(mirror_columns)]
    return out


def query_versions(
    features: NDArray[np.float64], mirror_columns: Sequence[int]
) -> list[NDArray[np.float64]]:
    """The query's features and, if ``mirror_columns`` is not empty, its mirror image's."""

    if not mirror_columns:
        return [features]
    return [features, mirrored_features(features, mirror_columns)]


def nearer(values: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """The element-wise smallest of one score array per query version."""

    smallest: NDArray[np.float64] = np.minimum.reduce(list(values))
    return smallest


def mirrored_situation(situation: Situation) -> Situation:
    """The same situation, same key, with its tracking reflected (``tracking.mirrored``)."""

    return replace(situation, tracking=mirrored(situation.tracking))
