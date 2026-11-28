"""Synthetic variants of real situations, to grow a corpus for speed benchmarks.

For performance benchmarking only, never for quality claims (research program, P4-b;
docs/decisions.md, D15). Augmented situations must not enter an evaluation corpus.

Each transform keeps a situation valid for the distances: the possessing team still
attacks +x (orientation is preserved), and a player observed in every frame stays
observed in every frame (missing slots stay missing).

- ``mirror``: reflect across the pitch's long axis (y -> -y). Team shape and the
  defensive line are unchanged; the ball and players swap flanks.
- ``time_warp``: replay the situation at a smoothly varying speed, ``strength`` in
  (-1, 1); frame k is read at time ``k + strength * (T - 1) / pi * sin(pi * k / (T - 1))``
  frames (monotone, endpoints fixed) by linear interpolation.
- ``permute_players``: shuffle player slots within each team. Every distance here is
  computed from sets of positions, so this changes no feature beyond floating-point
  rounding (means are summed in a different order); it is the "role permutation" the
  program lists.
- ``jitter``: add independent Gaussian noise (``sigma`` metres) to every observed
  position.

``augmented_corpus(situations, teams, size, seed)`` yields the real situations, then
random variants of them (each transform applied at random) until there are ``size``.
A variant keeps its source's match and period, so excluding a query's match excludes
its variants too, and gets the id ``"<source id>+aug<n>"``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from nearest_neighbor_retrieval_algorithms.brute_force import Key, situation_key
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

AUGMENTED_MARKER = "+aug"


def mirror(tracking: TrackingSequence) -> TrackingSequence:
    def flip(values: NDArray[np.float64]) -> NDArray[np.float64]:
        out = values.copy()
        out[..., 1] = -out[..., 1]
        return out

    return replace(
        tracking,
        ball=flip(tracking.ball),
        home_players=flip(tracking.home_players),
        away_players=flip(tracking.away_players),
    )


def time_warp(tracking: TrackingSequence, strength: float) -> TrackingSequence:
    if not -1.0 < strength < 1.0:
        raise ValueError(f"strength must be in (-1, 1), got {strength}")
    n = len(tracking.timestamps)
    if n < 2:
        return tracking
    k = np.arange(n, dtype=np.float64)
    position = k + strength * (n - 1) / math.pi * np.sin(math.pi * k / (n - 1))
    position = np.clip(position, 0.0, n - 1.0)
    lower = np.minimum(np.floor(position).astype(np.int64), n - 2)
    fraction = position - lower

    def resample(values: NDArray[np.float64]) -> NDArray[np.float64]:
        weight = fraction.reshape((n,) + (1,) * (values.ndim - 1))
        out: NDArray[np.float64] = (1 - weight) * values[lower] + weight * values[lower + 1]
        return out

    return replace(
        tracking,
        ball=resample(tracking.ball),
        home_players=resample(tracking.home_players),
        away_players=resample(tracking.away_players),
    )


def permute_players(tracking: TrackingSequence, rng: np.random.Generator) -> TrackingSequence:
    return replace(
        tracking,
        home_players=tracking.home_players[:, rng.permutation(tracking.home_players.shape[1])],
        away_players=tracking.away_players[:, rng.permutation(tracking.away_players.shape[1])],
    )


def jitter(tracking: TrackingSequence, sigma: float, rng: np.random.Generator) -> TrackingSequence:
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")

    def noisy(values: NDArray[np.float64]) -> NDArray[np.float64]:
        out: NDArray[np.float64] = values + rng.normal(0.0, sigma, values.shape)
        return out  # NaN (unobserved) stays NaN

    return replace(
        tracking,
        ball=noisy(tracking.ball),
        home_players=noisy(tracking.home_players),
        away_players=noisy(tracking.away_players),
    )


@dataclass(frozen=True)
class AugmentationSettings:
    mirror_probability: float = 0.5
    max_time_warp: float = 0.3  # strength drawn uniformly from [-max, max]
    jitter_sigma_m: float = 0.5

    def __post_init__(self) -> None:
        if not 0 <= self.mirror_probability <= 1:
            raise ValueError("mirror_probability must be in [0, 1]")
        if not 0 <= self.max_time_warp < 1:
            raise ValueError("max_time_warp must be in [0, 1)")
        if self.jitter_sigma_m < 0:
            raise ValueError("jitter_sigma_m must be >= 0")


def augment(
    tracking: TrackingSequence, rng: np.random.Generator, settings: AugmentationSettings
) -> TrackingSequence:
    """One random variant: maybe mirrored, then time-warped, permuted and jittered."""

    if rng.random() < settings.mirror_probability:
        tracking = mirror(tracking)
    tracking = time_warp(tracking, rng.uniform(-settings.max_time_warp, settings.max_time_warp))
    tracking = permute_players(tracking, rng)
    return jitter(tracking, settings.jitter_sigma_m, rng)


def is_augmented(situation: Situation) -> bool:
    return AUGMENTED_MARKER in situation.id


def augmented_corpus(
    situations: Sequence[Situation],
    teams: Mapping[Key, str],
    size: int,
    seed: int = 0,
    settings: AugmentationSettings = AugmentationSettings(),
) -> Iterator[tuple[Situation, str]]:
    """``size`` (situation, possessing team) pairs: the real ones first, then variants.

    If ``size`` is below ``len(situations)``, a seeded random subset of the real
    situations is yielded instead. Variants cycle through the real situations in a
    seeded random order. The same arguments always yield the same corpus.
    """

    if size < 1 or not situations:
        raise ValueError("need size >= 1 and at least one situation")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(situations))
    if size <= len(situations):
        for i in sorted(order[:size].tolist()):
            situation = situations[i]
            yield situation, teams[situation_key(situation)]
        return
    for situation in situations:
        yield situation, teams[situation_key(situation)]
    for n in range(size - len(situations)):
        source = situations[int(order[n % len(situations)])]
        variant = Situation(
            id=f"{source.id}{AUGMENTED_MARKER}{n}",
            match_id=source.match_id,
            period=source.period,
            tracking=augment(source.tracking, rng, settings),
        )
        yield variant, teams[situation_key(source)]
