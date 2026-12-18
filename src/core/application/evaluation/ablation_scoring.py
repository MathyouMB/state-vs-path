"""Scoring E4's configurations (``experiments/e4/e4-no-a-correction/PROTOCOL.md``): one config's
forecasts on every target, its gains over the base rate, the macro-averaged Brier skill that
forward selection maximises, and match-level intervals for differences between configs."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import (
    FEATURE_GROUPS,
    DistanceSpec,
    Dtw,
    FeatureTable,
    WeightedGroup,
    distance_from_spec,
    feature_table,
)
from nearest_neighbor_retrieval_algorithms import Retriever
from situation_corpus import (
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    TARGET_NAMES,
    EvaluationCorpus,
    targets,
)
from soccer_situation_domain import SituationKey, situation_key

from .feature_taxonomy import GROUP_ORDER, INSTANTANEOUS_STATE
from .protocol import Rankings, cross_match_rankings
from .report import BASE, forecast_all
from .scoring import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    BootstrapInterval,
    match_draws,
    match_totals,
    paired_match_bootstrap,
    percentile_interval,
)

METHOD = "method"
MAX_NEIGHBOURS = 60  # as in ``run.MAX_NEIGHBOURS``: more than k, for neighbours without a label

# Every feature group, the carrier status as a column: the features E4's table holds.
EVERY_GROUP = DistanceSpec(
    "every_group", tuple(WeightedGroup(FEATURE_GROUPS[group]) for group in GROUP_ORDER)
)
# The groups of the corrected A, computed from each situation's final frame alone: the
# features its table holds.
FINAL_FRAME_GROUPS = DistanceSpec(
    "final_frame_groups",
    tuple(WeightedGroup(FEATURE_GROUPS[group]) for group in INSTANTANEOUS_STATE.eligible_groups),
    time=Dtw(0, INSTANTANEOUS_STATE.last_frames, INSTANTANEOUS_STATE.feature_frames),
)
TABLE_CHUNK = 50  # situations per task when the table is computed in several processes

_worker: dict[str, object] = {}


def _init_table_worker(corpus: EvaluationCorpus, spec: DistanceSpec) -> None:
    _worker["corpus"], _worker["spec"] = corpus, spec


def _table_chunk(indices: range) -> dict[SituationKey, NDArray[np.float64]]:
    corpus, spec = _worker["corpus"], _worker["spec"]
    assert isinstance(corpus, EvaluationCorpus) and isinstance(spec, DistanceSpec)

    chosen = [corpus.situations[index] for index in indices]
    return dict(feature_table(spec, chosen, corpus.teams).values)


def corpus_feature_table(
    corpus: EvaluationCorpus, workers: int = 1, spec: DistanceSpec = EVERY_GROUP
) -> FeatureTable:
    """The features of ``spec`` (every group's, over all their frames, by default) for every
    situation of ``corpus``, computed once for all of E4's configs; in ``workers`` processes,
    with identical values."""

    if workers == 1:
        return feature_table(spec, corpus.situations, corpus.teams)

    total = len(corpus.situations)
    chunks = [
        range(start, min(start + TABLE_CHUNK, total)) for start in range(0, total, TABLE_CHUNK)
    ]
    values: dict[SituationKey, NDArray[np.float64]] = {}
    with ProcessPoolExecutor(
        workers, initializer=_init_table_worker, initargs=(corpus, spec)
    ) as executor:
        for chunk in executor.map(_table_chunk, chunks):
            values.update(chunk)

    ordered_values = {
        situation_key(situation): values[situation_key(situation)]
        for situation in corpus.situations
    }
    return FeatureTable(spec.feature_names, ordered_values)


@dataclass(frozen=True)
class FeatureDifference:
    """How one feature at the final frame differs between two tables: in how many situations,
    and by how much at most."""

    feature: str
    situations: int
    differing: int
    largest: float


def feature_differences(
    first: FeatureTable, second: FeatureTable, names: Sequence[str]
) -> list[FeatureDifference]:
    """For each of ``names``, the situations whose last-row value differs between the tables
    (NaN equal to NaN), such as the features of the whole situation against those of its
    final frame alone."""

    keys = list(first.values)
    final_first = np.stack([first.raw(key, names)[-1] for key in keys])
    final_second = np.stack([second.raw(key, names)[-1] for key in keys])

    same = (final_first == final_second) | (np.isnan(final_first) & np.isnan(final_second))
    gaps = np.where(same, 0.0, np.abs(final_first - final_second))
    gaps = np.nan_to_num(gaps, nan=np.inf)

    return [
        FeatureDifference(
            name, len(keys), int((~same[:, column]).sum()), float(gaps[:, column].max())
        )
        for column, name in enumerate(names)
    ]


def base_rate_scores(scores: ConfigScores) -> ConfigScores:
    """The global base rate's scores on the situations of ``scores``: its own forecasts are
    the base rate's."""

    return ConfigScores(
        {
            target: TargetScores(
                target_scores.keys,
                target_scores.base_brier,
                target_scores.base_log_loss,
                target_scores.base_brier,
                target_scores.base_log_loss,
            )
            for target, target_scores in scores.by_target.items()
        }
    )


@dataclass(frozen=True)
class TargetScores:
    """One config's per-situation scores on one target, beside the base rate's."""

    keys: tuple[SituationKey, ...]
    brier: NDArray[np.float64]
    log_loss: NDArray[np.float64]
    base_brier: NDArray[np.float64]
    base_log_loss: NDArray[np.float64]

    @property
    def matches(self) -> list[str]:
        return [match for match, _ in self.keys]


@dataclass(frozen=True)
class ConfigScores:
    """One config's scores on every target, by target name, and the seconds ranking took."""

    by_target: Mapping[str, TargetScores]
    ranking_seconds: float = 0.0

    @property
    def situations(self) -> int:
        """How many situations were queries: those of the target with the most labels."""

        return max(len(scores.keys) for scores in self.by_target.values())


@dataclass(frozen=True)
class TargetSummary:
    """Mean scores on one target, the base rate's, and the gains and skill over it."""

    target: str
    situations: int
    brier: float
    log_loss: float
    base_brier: float
    base_log_loss: float

    @property
    def brier_gain(self) -> float:
        return self.base_brier - self.brier

    @property
    def log_loss_gain(self) -> float:
        return self.base_log_loss - self.log_loss

    @property
    def brier_skill(self) -> float:
        return 1 - self.brier / self.base_brier


def summaries(scores: ConfigScores) -> list[TargetSummary]:
    """Each target's means, in ``TARGET_NAMES`` order; a ``ValueError`` if a base rate's Brier
    score is not positive, which would leave the skill undefined."""

    summary = []
    for target in TARGET_NAMES:
        by_situation = scores.by_target[target]
        base_brier = float(by_situation.base_brier.mean())
        if not base_brier > 0:
            raise ValueError(f"{target}: the base rate's Brier score is {base_brier}")

        summary.append(
            TargetSummary(
                target,
                len(by_situation.keys),
                float(by_situation.brier.mean()),
                float(by_situation.log_loss.mean()),
                base_brier,
                float(by_situation.base_log_loss.mean()),
            )
        )

    return summary


def selection_score(scores: ConfigScores) -> float:
    """The macro-averaged Brier skill over the three targets: what forward selection
    maximises."""

    return float(np.mean([summary.brier_skill for summary in summaries(scores)]))


def mean_brier_gain(scores: ConfigScores) -> float:
    """The mean raw Brier gain over the three targets, as E1–E3 reported it."""

    return float(np.mean([summary.brier_gain for summary in summaries(scores)]))


def undefined_situations(spec: DistanceSpec, table: FeatureTable) -> list[SituationKey]:
    """The situations with a compared frame in which none of ``spec``'s groups is defined.

    The frame cost skips a group that is undefined in a frame, and is undefined itself when
    every group is; such a situation's distance to every other is then undefined, so a
    config with any is not supported (``experiments/e4/e4-no-a-correction/PROTOCOL.md``, missing
    values). A flag is always defined."""

    if spec.flag is not None:
        return []

    columns = []
    start = 0
    for weighted in spec.groups:
        width = len(weighted.group.features)
        columns.append(range(start, start + width))
        start += width

    undefined = []
    for key in table.values:
        raw = table.raw(key, spec.feature_names)
        defined = np.zeros(len(raw), dtype=bool)
        for group_columns in columns:
            defined |= ~np.isnan(raw[:, list(group_columns)]).any(axis=1)

        if not defined.all():
            undefined.append(key)

    return undefined


def score_config(
    spec: DistanceSpec,
    corpus: EvaluationCorpus,
    table: FeatureTable,
    retriever: Retriever,
    workers: int = 1,
) -> ConfigScores:
    """Rank every situation's precedents from other matches under ``spec``, reading the
    features from ``table``, and score the forecasts at k = 20 on every target."""

    names = list(spec.feature_names)
    if spec.flag is not None:
        names.append(spec.flag.feature.name)

    distance = distance_from_spec(spec, corpus.teams, cache=True, table=table.select(names))
    situations = list(corpus.situations)

    start = time.perf_counter()
    rankings = cross_match_rankings(
        situations, distance, retriever, MAX_NEIGHBOURS, workers=workers
    )
    seconds = time.perf_counter() - start

    return scores_from_rankings(rankings, corpus, seconds)


def scores_from_rankings(
    rankings: Rankings, corpus: EvaluationCorpus, ranking_seconds: float = 0.0
) -> ConfigScores:
    """The forecasts of ``rankings`` at k = 20, scored on every target beside the base rate."""

    keys = [situation_key(situation) for situation in corpus.situations]
    by_target = {}
    for target in targets(corpus.outcomes, TARGET_NAMES):
        scored = forecast_all(target, {METHOD: rankings}, keys, PRIMARY_K, DEFAULT_PRIOR_STRENGTH)
        method, base = scored[METHOD], scored[BASE]
        by_target[target.name] = TargetScores(
            method.forecasts.keys, method.brier, method.log_loss, base.brier, base.log_loss
        )

    return ConfigScores(by_target, ranking_seconds)


@dataclass(frozen=True)
class ScoreDifference:
    """``a`` minus ``b`` on one target and metric, in gain: positive when ``a`` forecasts
    better. ``interval`` resamples matches."""

    target: str
    metric: str
    interval: BootstrapInterval


def gain_differences(
    a: ConfigScores,
    b: ConfigScores,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> list[ScoreDifference]:
    """Gain(a) − Gain(b) on every target, for the Brier score and the log-loss, with
    match-level intervals. The base rate is the same for both, so it cancels."""

    differences = []
    for target in TARGET_NAMES:
        first, second = a.by_target[target], b.by_target[target]
        check_same_situations(first, second, target)

        for metric in ("brier", "log_loss"):
            interval = paired_match_bootstrap(
                getattr(second, metric),
                getattr(first, metric),
                first.matches,
                n_resamples=n_resamples,
                seed=seed,
            )
            differences.append(ScoreDifference(target, metric, interval))

    return differences


def check_same_situations(a: TargetScores, b: TargetScores, target: str) -> None:
    """A ``ValueError`` unless both were scored on the same situations, in the same order."""

    if a.keys != b.keys:
        raise ValueError(f"{target}: the two configs were scored on different situations")


def selection_score_difference(
    a: ConfigScores,
    b: ConfigScores,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> BootstrapInterval:
    """selection_score(a) − selection_score(b), with an interval from resampling matches:
    each resample draws the matches once, for all three targets together."""

    match_order = list(dict.fromkeys(a.by_target[TARGET_NAMES[0]].matches))
    draws = match_draws(len(match_order), n_resamples=n_resamples, seed=seed)

    resampled_skills = []
    for target in TARGET_NAMES:
        first, second = a.by_target[target], b.by_target[target]
        check_same_situations(first, second, target)

        totals = [
            draws @ match_totals(values, first.matches, match_order)[0]
            for values in (first.brier, second.brier, first.base_brier)
        ]
        brier_a, brier_b, base = totals
        resampled_skills.append((brier_b - brier_a) / base)

    resampled = np.mean(resampled_skills, axis=0)
    observed = selection_score(a) - selection_score(b)
    return percentile_interval(observed, resampled)


def same_population(scores: Sequence[ConfigScores]) -> bool:
    """Whether every config was scored on the same situations for every target."""

    return all(
        scores[0].by_target[target].keys == other.by_target[target].keys
        for other in scores[1:]
        for target in TARGET_NAMES
    )
