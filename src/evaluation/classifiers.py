"""Classifier baselines: forecast an outcome straight from a situation's state features.

    gradient_boosting   gradient-boosted trees on the interaction distance's features

A classifier retrieves nothing. It is the non-retrieval baseline: the same state
features the retrieval methods compare (``InteractionAwareDistance.frame_features``),
summarised into one fixed-length vector per situation and fed to scikit-learn's
``HistGradientBoostingClassifier``. Like every learned method it is refitted for each
held-out match, on the other matches only, once per target (docs/decisions.md, D6).
A classifier's forecast does not depend on k.

Features, settings and what this baseline does not do: ``docs/methods/gradient_boosting.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier

from distance_similarity_functions.interaction import InteractionAwareDistance
from segmentation.situations import PREFIX_SECONDS
from soccer_situation_domain.situation import SituationKey, situation_key

from .corpus import EvaluationCorpus
from .protocol import Forecasts, Target, held_out_base_rate

GRADIENT_BOOSTING = "gradient_boosting"

BLOCK_SECONDS = 1.0


def summary_blocks(situation_seconds: float) -> int:
    """How many blocks of about ``BLOCK_SECONDS`` summarise a situation of this length."""

    return round(situation_seconds / BLOCK_SECONDS)


SUMMARY_BLOCKS = summary_blocks(PREFIX_SECONDS)


@dataclass(frozen=True)
class GradientBoostingConfig:
    """Hyperparameters: scikit-learn's defaults, untuned (D6: no test-set tuning)."""

    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0

    def classifier(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
        )


CLASSIFIERS: dict[str, GradientBoostingConfig] = {GRADIENT_BOOSTING: GradientBoostingConfig()}


def block_means(block: NDArray[np.float64]) -> NDArray[np.float64]:
    """(F,) each column's mean over the block's defined values; NaN if it has none."""

    defined = ~np.isnan(block)
    counts = defined.sum(axis=0)
    sums = np.where(defined, block, 0.0).sum(axis=0)
    means: NDArray[np.float64] = np.divide(
        sums, counts, out=np.full(block.shape[1], np.nan), where=counts > 0
    )
    return means


def summary_features(
    frame_features: NDArray[np.float64],
    carrier_assigned: NDArray[np.bool_],
    blocks: int = SUMMARY_BLOCKS,
) -> NDArray[np.float64]:
    """((blocks + 1) * (F + 1),) one situation's fixed-length feature vector.

    The columns are the F per-frame features and whether a ball carrier is assigned.
    The vector is each column's mean over each of ``blocks`` equal blocks of frames,
    in time order, then each column's value at the last frame. NaN (an
    undefined interaction feature) is left for the classifier to handle.
    """

    if frame_features.ndim != 2 or carrier_assigned.shape != (len(frame_features),):
        raise ValueError(
            f"expected (T, F) features and (T,) flags, got {frame_features.shape} "
            f"and {carrier_assigned.shape}"
        )
    if len(frame_features) < blocks:
        raise ValueError(f"need at least {blocks} frames, got {len(frame_features)}")
    columns = np.column_stack([frame_features, carrier_assigned.astype(np.float64)])
    means = [block_means(block) for block in np.array_split(columns, blocks)]
    return np.concatenate([*means, columns[-1]])


def situation_features(
    corpus: EvaluationCorpus, blocks: int = SUMMARY_BLOCKS
) -> dict[SituationKey, NDArray[np.float64]]:
    """Every situation's ``summary_features``, from the interaction distance's frame features."""

    distance = InteractionAwareDistance(corpus.teams)
    features = {}
    for situation in corpus.situations:
        frame_features, carrier_assigned = distance.frame_features_and_flags(situation)
        features[situation_key(situation)] = summary_features(
            frame_features, carrier_assigned, blocks
        )
    return features


def fold_probabilities(
    training_features: NDArray[np.float64],
    training_labels: NDArray[np.int64],
    query_features: NDArray[np.float64],
    prior: NDArray[np.float64],
    config: GradientBoostingConfig,
) -> NDArray[np.float64]:
    """(n, C) forecasts for the queries from a classifier fitted on the training rows.

    A class absent from the training labels gets its probability from ``prior`` (the
    fold's base rate), and the classifier's forecast is scaled to fill the rest, so every
    class keeps a probability above zero. A feature with no defined training value is
    left out of the fit.
    """

    present = np.unique(training_labels)
    if len(present) == 1:
        fitted = np.ones((len(query_features), 1))
    else:
        # scikit-learn's binning fails on a column with no defined values.
        informative = ~np.isnan(training_features).all(axis=0)
        model = config.classifier().fit(training_features[:, informative], training_labels)
        fitted = model.predict_proba(query_features[:, informative])
    absent = np.setdiff1d(np.arange(len(prior)), present)
    probs = np.empty((len(query_features), len(prior)))
    probs[:, present] = fitted * (1.0 - prior[absent].sum())
    probs[:, absent] = prior[absent]
    return probs


def classifier_forecasts(
    target: Target,
    keys: Sequence[SituationKey],
    features: Mapping[SituationKey, NDArray[np.float64]],
    config: GradientBoostingConfig,
) -> Forecasts:
    """Forecast every labelled query from a classifier fitted on the other matches.

    Covers the same queries, in the same order, as ``base_rate_forecasts``.
    """

    queries = [key for key in keys if target.labels.get(key) is not None]
    labelled = [key for key, label in target.labels.items() if label is not None]
    rows: dict[SituationKey, NDArray[np.float64]] = {}
    for held_out in dict.fromkeys(match for match, _ in queries):
        training = [key for key in labelled if key[0] != held_out]
        held_out_queries = [key for key in queries if key[0] == held_out]
        probs = fold_probabilities(
            np.array([features[key] for key in training]),
            np.array([target.labels[key] for key in training], dtype=np.int64),
            np.array([features[key] for key in held_out_queries]),
            held_out_base_rate(target, held_out),
            config,
        )
        rows.update(zip(held_out_queries, probs, strict=True))
    return Forecasts(
        keys=tuple(queries),
        probs=np.array([rows[key] for key in queries]).reshape(len(queries), len(target.classes)),
        y=np.array([target.labels[key] for key in queries], dtype=np.int64),
    )
