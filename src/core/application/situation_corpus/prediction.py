"""Turn labels into forecasts: the global base rate and the k-nearest-precedent distribution.

Base rate
    Class frequencies in the training corpus, with add-one (Laplace) smoothing so that
    a class never seen in training still gets a small probability:
        p_c = (n_c + 1) / (N + C)

Precedent distribution
    The outcome frequencies of the k retrieved neighbours, shrunk toward the base rate
    by ``prior_strength`` pseudo-observations:
        p_c = (k_c + s * base_c) / (k + s)
    With s = 0 this is the raw neighbour frequency (and can be exactly 0, which
    log-loss punishes without bound); larger s pulls small neighbour sets toward the
    base rate. Every forecast therefore sums to 1 and is strictly positive.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

DEFAULT_PRIOR_STRENGTH = 1.0
PRIMARY_K = 20  # precedents per forecast, fixed in advance (D6)


def _counts(labels: NDArray[np.int64], n_classes: int) -> NDArray[np.float64]:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")
    if len(labels) and (labels.min() < 0 or labels.max() >= n_classes):
        raise ValueError(f"labels must lie in [0, {n_classes})")

    return np.bincount(labels, minlength=n_classes).astype(np.float64)


def base_rate(train_labels: NDArray[np.int64], n_classes: int) -> NDArray[np.float64]:
    """(C,) add-one-smoothed class frequencies of the training labels."""

    if n_classes < 2:
        raise ValueError("need at least two classes")

    rate: NDArray[np.float64] = (_counts(train_labels, n_classes) + 1.0) / (
        len(train_labels) + n_classes
    )
    return rate


def precedent_distribution(
    neighbour_labels: NDArray[np.int64],
    prior: NDArray[np.float64],
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> NDArray[np.float64]:
    """(C,) outcome distribution of the retrieved neighbours, shrunk toward ``prior``."""

    if prior.ndim != 1 or not np.isclose(prior.sum(), 1.0) or (prior <= 0).any():
        raise ValueError("prior must be a strictly positive distribution")
    if prior_strength < 0 or not np.isfinite(prior_strength):
        raise ValueError(f"prior_strength must be finite and >= 0, got {prior_strength}")

    counts = _counts(neighbour_labels, len(prior))
    total = len(neighbour_labels) + prior_strength
    if total == 0:
        raise ValueError("no neighbours and no prior strength: the forecast is undefined")

    forecast: NDArray[np.float64] = (counts + prior_strength * prior) / total
    return forecast
