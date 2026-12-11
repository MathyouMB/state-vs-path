"""The end-state family fitted per held-out match: scales, imputation and the hybrid's weight.

    end_state_per_fold   ``end_state``, its scales and undefined values fitted per fold
    end_state_dtw        the same features after every frame, compared under DTW
    end_state_hybrid     the two added, with a weight chosen on the training matches

Each is a ``fit`` for ``protocol.per_fold_rankings``: given the situations of every match but
the held-out one, it fits the scales (standard deviations) and the undefined carrier values
(means) on their end states, and nothing else. The held-out match is scaled with those values.
No outcome label is read, except by the hybrid, which reads the *training* matches' labels to
choose its weight (``validate_weighting``); the held-out match's labels are never read.

What it is for and how it is checked: ``docs/methods/end_state_dtw.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import (
    DistanceFunction,
    EndStateDistance,
    EndStateDTWDistance,
    EndStateHybridDistance,
    EndStateScaling,
    HybridWeighting,
    end_state_distances,
    fit_scaling,
    grouped_cost_dtw,
    nearer,
    query_versions,
)
from situation_corpus import (
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    Target,
    base_rate,
    precedent_distribution,
)
from soccer_situation_domain import Situation, SituationKey, situation_key

from .scoring import brier_scores

FoldKind = Literal["end_state", "end_state_dtw"]
RawSequences = Mapping[SituationKey, NDArray[np.float64]]

# The end-state weights the hybrid's validation tries, from all DTW to all end state.
HYBRID_WEIGHTS = tuple(round(step / 10, 1) for step in range(11))
VALIDATION_QUERIES = 1000  # training situations each fold's validation forecasts
VALIDATION_CHUNK = 256  # candidates scored per kernel call in the validation


def fold_scaling(training: Sequence[Situation], raw_sequences: RawSequences) -> EndStateScaling:
    """The scales and undefined values of the training situations' end states."""

    end_states = np.array([raw_sequences[situation_key(situation)][-1] for situation in training])
    return fit_scaling(end_states)


@dataclass(frozen=True)
class EndStateFoldFitter:
    """A picklable ``fit``: ``end_state`` or ``end_state_dtw`` with the training matches' scaling.

    ``raw_sequences`` holds every situation's ``raw_state_sequence``, computed once for the
    whole evaluation.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    raw_sequences: RawSequences = field(repr=False)
    kind: FoldKind

    def __call__(self, training: Sequence[Situation]) -> DistanceFunction:
        scaling = fold_scaling(training, self.raw_sequences)
        if self.kind == "end_state":
            end_states = {key: sequence[-1] for key, sequence in self.raw_sequences.items()}
            return EndStateDistance(
                self.possessing_teams, cache=True, scaling=scaling, raw_states=end_states
            )

        return EndStateDTWDistance(
            self.possessing_teams, scaling, cache=True, raw_sequences=self.raw_sequences
        )


@dataclass(frozen=True)
class ValidatedHybrid:
    """The hybrid a fold fitted, with each tried weight's validation score.

    Scores like the hybrid it holds; ``fitted_parameters`` adds the scores as
    ``validation_brier:<weight>``.
    """

    hybrid: EndStateHybridDistance
    validation_brier: Mapping[float, float]

    def __call__(self, a: Situation, b: Situation) -> float:
        return self.hybrid(a, b)

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        return self.hybrid.distances_to(query, candidates)

    def lower_bounds_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        return self.hybrid.lower_bounds_to(query, candidates)

    def fitted_parameters(self) -> dict[str, float]:
        scores = {f"validation_brier:{w:g}": brier for w, brier in self.validation_brier.items()}
        return {**self.hybrid.fitted_parameters(), **scores}


@dataclass(frozen=True)
class EndStateHybridFitter:
    """A picklable ``fit``: the hybrid with the training matches' scaling, spreads and weight.

    ``targets`` holds the labels of every situation, but a fit reads those of its training
    situations only.
    """

    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    raw_sequences: RawSequences = field(repr=False)
    targets: tuple[Target, ...] = field(repr=False)
    validation_queries: int = VALIDATION_QUERIES
    weights: tuple[float, ...] = HYBRID_WEIGHTS
    k: int = PRIMARY_K
    prior_strength: float = DEFAULT_PRIOR_STRENGTH
    seed: int = 0

    def __call__(self, training: Sequence[Situation]) -> ValidatedHybrid:
        scaling = fold_scaling(training, self.raw_sequences)
        dtw = EndStateDTWDistance(
            self.possessing_teams, scaling, cache=True, raw_sequences=self.raw_sequences
        )

        keys = {situation_key(situation) for situation in training}
        training_targets = [
            Target(target.name, target.classes, {key: target.labels.get(key) for key in keys})
            for target in self.targets
        ]
        weighting, scores = validate_weighting(dtw, training, training_targets, self)
        return ValidatedHybrid(EndStateHybridDistance(dtw, weighting), scores)


@dataclass(frozen=True)
class ValidationParts:
    """The two parts of the hybrid from each validation query to every training situation.

    ``end_state[v][q]`` and ``dtw[v][q]`` are (N,) for version v of query q (the query, then
    its mirror image) against the training situations in ``keys`` order; ``own_match[q]``
    marks the query's own match, which is never its candidate.
    """

    keys: tuple[SituationKey, ...]
    queries: tuple[SituationKey, ...]
    end_state: list[NDArray[np.float64]]  # (Q, N) per version
    dtw: list[NDArray[np.float64]]
    own_match: NDArray[np.bool_]  # (Q, N)

    def spreads(self) -> tuple[float, float]:
        """Each part's median over the validation pairs, mirror image taken into account."""

        candidate = ~self.own_match
        return (
            float(np.median(nearer(self.end_state)[candidate])),
            float(np.median(nearer(self.dtw)[candidate])),
        )

    def nearest_first(self, weighting: HybridWeighting) -> NDArray[np.int64]:
        """(Q, N) each query's training situations by increasing hybrid distance, ties by
        key; its own match's situations last."""

        combined = nearer(
            [
                weighting.combine(end_state, dtw)
                for end_state, dtw in zip(self.end_state, self.dtw, strict=True)
            ]
        )

        combined[self.own_match] = np.inf
        order: NDArray[np.int64] = np.argsort(combined, axis=1, kind="stable")
        return order


def validation_parts(
    dtw: EndStateDTWDistance, training: Sequence[Situation], queries: int, seed: int
) -> ValidationParts:
    """``ValidationParts`` for ``queries`` training situations drawn with ``seed``."""

    ordered = sorted(training, key=situation_key)
    keys = tuple(situation_key(situation) for situation in ordered)
    if len({match for match, _ in keys}) < 2:
        raise ValueError("the hybrid's validation needs at least two training matches")

    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(len(ordered), size=min(queries, len(ordered)), replace=False))
    chosen = [ordered[int(i)] for i in picks]

    stacked = np.stack([dtw.frame_features(situation) for situation in ordered], axis=-1)
    chunks = [
        np.ascontiguousarray(stacked[:, :, start : start + VALIDATION_CHUNK])
        for start in range(0, len(ordered), VALIDATION_CHUNK)
    ]
    del stacked

    versions = 2 if dtw.mirror_columns else 1
    end_state = [np.empty((len(chosen), len(ordered))) for _ in range(versions)]
    over_time = [np.empty((len(chosen), len(ordered))) for _ in range(versions)]
    for row, query in enumerate(chosen):
        for v, version in enumerate(query_versions(dtw.frame_features(query), dtw.mirror_columns)):
            end_state[v][row] = np.concatenate([end_state_distances(version, c) for c in chunks])
            over_time[v][row] = np.concatenate(
                [
                    grouped_cost_dtw(version, c, dtw.cost_terms(c.shape[1]), dtw.window)
                    for c in chunks
                ]
            )

    matches = np.array([match for match, _ in keys])
    own_match = matches[None, :] == np.array([query.match_id for query in chosen])[:, None]
    return ValidationParts(
        keys, tuple(situation_key(query) for query in chosen), end_state, over_time, own_match
    )


def validate_weighting(
    dtw: EndStateDTWDistance,
    training: Sequence[Situation],
    targets: Sequence[Target],
    fitter: EndStateHybridFitter,
) -> tuple[HybridWeighting, dict[float, float]]:
    """The weight with the lowest mean Brier score over ``targets`` on validation queries from
    the training situations, each forecast from its k nearest training situations of other
    matches; and every weight's score. Ties go to the smaller weight."""

    parts = validation_parts(dtw, training, fitter.validation_queries, fitter.seed)
    end_state_spread, dtw_spread = parts.spreads()

    scores: dict[float, float] = {}
    for weight in fitter.weights:
        weighting = HybridWeighting(weight, end_state_spread, dtw_spread)
        order = parts.nearest_first(weighting)

        scores[weight] = float(
            np.mean(
                [
                    validation_brier(target, parts, order, fitter.k, fitter.prior_strength)
                    for target in targets
                ]
            )
        )

    best = min(fitter.weights, key=lambda weight: (scores[weight], weight))
    return HybridWeighting(best, end_state_spread, dtw_spread), scores


def validation_brier(
    target: Target,
    parts: ValidationParts,
    order: NDArray[np.int64],
    k: int,
    prior_strength: float,
) -> float:
    """The mean Brier score of the validation queries' forecasts for one target, each from the
    outcomes of its k nearest labelled training situations of other matches, shrunk toward the
    base rate of those other matches."""

    labels = np.array([_label(target, key) for key in parts.keys], dtype=np.int64)
    labelled = labels >= 0
    matches = np.array([match for match, _ in parts.keys])

    forecasts, outcomes = [], []
    for row, query in enumerate(parts.queries):
        outcome = target.labels.get(query)
        if outcome is None:
            continue

        neighbours = order[row][labelled[order[row]] & ~parts.own_match[row][order[row]]][:k]
        prior = base_rate(labels[labelled & (matches != query[0])], len(target.classes))
        forecasts.append(precedent_distribution(labels[neighbours], prior, prior_strength))
        outcomes.append(outcome)

    if not forecasts:
        raise ValueError(f"{target.name}: no validation query has a label")

    return float(brier_scores(np.array(forecasts), np.array(outcomes, dtype=np.int64)).mean())


def _label(target: Target, key: SituationKey) -> int:
    """The situation's class index, or -1 if its label is undefined."""

    label = target.labels.get(key)
    return -1 if label is None else label
