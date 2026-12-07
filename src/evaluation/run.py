"""One evaluation run, end to end: rank, fit the classifiers, forecast, score, compare, write.

    config = EvaluationConfig(methods=("ball", "multi_agent"))
    for label, corpus in runs_required(load_corpus(corpus_dir, ["metrica", "pff"])):
        result = evaluate(corpus, config)
        write_result(result, output_dir / label)

``runs_required`` applies D8: when SoccerTrack is in the corpus, every result is also
produced without it. Everything here is deterministic; ``workers`` and ``retriever`` only
change speed.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from distance_similarity_functions.end_state import VELOCITY_LAG_FRAMES
from segmentation.situations import PREFIX_SECONDS
from soccer_situation_domain.situation import situation_key
from soccer_situation_domain.tracking import FRAME_SECONDS
from visualization.calibration import ReliabilityCurve, calibration_figure

from .classifiers import CLASSIFIERS, classifier_forecasts, situation_features, summary_blocks
from .corpus import EvaluationCorpus
from .forecasting.prediction import DEFAULT_PRIOR_STRENGTH, PRIMARY_K
from .forecasting.scoring import DEFAULT_BOOTSTRAP_RESAMPLES, calibration_bins
from .methods import BRUTE, END_STATE, METHODS, RETRIEVERS
from .protocol import Rankings, Target
from .report import (
    Comparison,
    Scored,
    comparisons,
    forecast_all,
    score,
    write_comparisons_csv,
    write_scores_csv,
)
from .targets import TARGET_NAMES, targets

K_GRID = (5, 10, 20, 40)  # a sensitivity check, never used to pick a k
MAX_NEIGHBOURS = 60  # > max(K_GRID), leaving room for neighbours with an undefined label
SOCCERTRACK = "soccertrack"
WITHOUT_SOCCERTRACK = "without_soccertrack"
MIN_SITUATION_SECONDS = 1.0
CALIBRATION_TARGET = "final_third"
CALIBRATION_BINS = 10
CALIBRATION_DPI = 130


@dataclass(frozen=True)
class EvaluationConfig:
    """Every setting of a run. The defaults are the protocol in D6.

    ``situation_seconds`` is the length the corpus was cut at (``load_corpus``).
    ``last_seconds`` is how much of each situation's end a method compares, by method and to the
    nearest frame. A method it does not name keeps its default: 0.2 s for ``end_state``, the
    whole situation for the others.
    """

    methods: tuple[str, ...] = tuple(METHODS)
    classifiers: tuple[str, ...] = tuple(CLASSIFIERS)
    targets: tuple[str, ...] = TARGET_NAMES
    situation_seconds: float = PREFIX_SECONDS
    last_seconds: dict[str, float] = field(default_factory=dict)
    k: int = PRIMARY_K
    k_grid: tuple[int, ...] = K_GRID
    prior_strength: float = DEFAULT_PRIOR_STRENGTH
    max_neighbours: int = MAX_NEIGHBOURS
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    seed: int = 0
    workers: int = 1
    retriever: str = BRUTE

    def __post_init__(self) -> None:
        unknown = [method for method in self.methods if method not in METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {list(METHODS)}")
        unknown = [name for name in self.classifiers if name not in CLASSIFIERS]
        if unknown:
            raise ValueError(f"unknown classifiers {unknown}; choose from {list(CLASSIFIERS)}")
        unknown = [target for target in self.targets if target not in TARGET_NAMES]
        if unknown:
            raise ValueError(f"unknown targets {unknown}; choose from {list(TARGET_NAMES)}")
        if not self.methods or not self.targets:
            raise ValueError("choose at least one method and one target")
        if not MIN_SITUATION_SECONDS <= self.situation_seconds < math.inf:
            raise ValueError(
                f"situation_seconds must be at least {MIN_SITUATION_SECONDS:g}, "
                f"got {self.situation_seconds:g}"
            )
        for method, seconds in self.last_seconds.items():
            self._check_last_seconds(method, seconds)
        if min(self.all_k) < 1:
            raise ValueError("every k must be >= 1")
        if self.max_neighbours <= max(self.all_k):
            raise ValueError(
                f"max_neighbours ({self.max_neighbours}) must exceed the largest k "
                f"({max(self.all_k)}), to leave room for neighbours with no label"
            )
        if self.retriever not in RETRIEVERS:
            raise ValueError(
                f"unknown retriever {self.retriever!r}; choose from {list(RETRIEVERS)}"
            )
        if self.workers < 1 or self.bootstrap_resamples < 1:
            raise ValueError("workers and bootstrap_resamples must be >= 1")

    def _check_last_seconds(self, method: str, seconds: float) -> None:
        if method not in self.methods:
            raise ValueError(f"last_seconds: {method!r} is not one of this run's methods")
        if METHODS[method].learned:
            raise ValueError(f"last_seconds: {method} always reads the whole situation")
        longest = round(self.situation_seconds / FRAME_SECONDS)
        if method == END_STATE:
            longest -= VELOCITY_LAG_FRAMES  # the first averaged frame's velocity needs them
        if not FRAME_SECONDS <= seconds < math.inf or round(seconds / FRAME_SECONDS) > longest:
            raise ValueError(
                f"last_seconds: {method} takes {FRAME_SECONDS:g} to {longest * FRAME_SECONDS:g} "
                f"in situations of {self.situation_seconds:g} s, got {seconds:g}"
            )

    def last_frames(self, method: str) -> int | None:
        """How many of each situation's last frames ``method`` compares; None: its default."""

        seconds = self.last_seconds.get(method)
        return None if seconds is None else round(seconds / FRAME_SECONDS)

    @property
    def all_k(self) -> tuple[int, ...]:
        """The sensitivity grid plus the primary k, in increasing order."""

        return tuple(sorted({*self.k_grid, self.k}))


@dataclass(frozen=True)
class TargetResult:
    target: Target
    by_k: dict[int, dict[str, Scored]]  # k -> method -> scores (base rate first)
    comparisons: list[Comparison]  # at the primary k


@dataclass(frozen=True)
class EvaluationResult:
    config: EvaluationConfig
    corpus: EvaluationCorpus
    targets: dict[str, TargetResult]
    ranking_seconds: dict[str, float] = field(default_factory=dict)
    classifier_seconds: dict[str, float] = field(default_factory=dict)


def runs_required(corpus: EvaluationCorpus) -> list[tuple[str, EvaluationCorpus]]:
    """The corpora to evaluate, labelled: the corpus, and without SoccerTrack if present (D8).

    The label is the output sub-folder; the full corpus has the empty label.
    """

    runs = [("", corpus)]
    if SOCCERTRACK in corpus.datasets.values():
        runs.append((WITHOUT_SOCCERTRACK, corpus.without_dataset(SOCCERTRACK)))
    return runs


def rank_all(
    corpus: EvaluationCorpus,
    config: EvaluationConfig,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> tuple[dict[str, Rankings], dict[str, float]]:
    """Every method's rankings, and the seconds each took."""

    rankings: dict[str, Rankings] = {}
    seconds: dict[str, float] = {}
    for name in config.methods:

        def progress(done: int, total: int, name: str = name) -> None:
            if on_progress is not None:
                on_progress(name, done, total)

        start = time.perf_counter()
        rankings[name] = METHODS[name].rank(
            corpus,
            config.max_neighbours,
            config.workers,
            progress,
            RETRIEVERS[config.retriever](),
            config.last_frames(name),
        )
        seconds[name] = time.perf_counter() - start
    return rankings, seconds


def _classify_all(
    corpus: EvaluationCorpus, config: EvaluationConfig, chosen: Sequence[Target]
) -> tuple[dict[str, dict[str, Scored]], dict[str, float]]:
    """Every classifier's scored forecasts by target, and the seconds each classifier took."""

    keys = [situation_key(situation) for situation in corpus.situations]
    blocks = summary_blocks(config.situation_seconds)
    features = situation_features(corpus, blocks) if config.classifiers else {}
    classified: dict[str, dict[str, Scored]] = {target.name: {} for target in chosen}
    seconds: dict[str, float] = {}
    for name in config.classifiers:
        start = time.perf_counter()
        for target in chosen:
            forecasts = classifier_forecasts(target, keys, features, CLASSIFIERS[name])
            classified[target.name][name] = score(forecasts)
        seconds[name] = time.perf_counter() - start
    return classified, seconds


def evaluate(
    corpus: EvaluationCorpus,
    config: EvaluationConfig,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> EvaluationResult:
    """Rank with every method and fit every classifier, then forecast, score and compare
    every target."""

    if len(corpus.matches) < 2:
        raise ValueError("leave-one-match-out needs at least two matches")
    rankings, ranking_seconds = rank_all(corpus, config, on_progress)
    chosen = targets(corpus.outcomes, config.targets)
    classified, classifier_seconds = _classify_all(corpus, config, chosen)
    keys = [situation_key(situation) for situation in corpus.situations]
    results: dict[str, TargetResult] = {}
    for target in chosen:
        by_k = {
            k: forecast_all(
                target, rankings, keys, k, config.prior_strength, classified[target.name]
            )
            for k in config.all_k
        }
        compared = comparisons(
            by_k[config.k],
            classifiers=config.classifiers,
            n_resamples=config.bootstrap_resamples,
            seed=config.seed,
        )
        results[target.name] = TargetResult(target, by_k, compared)
    return EvaluationResult(config, corpus, results, ranking_seconds, classifier_seconds)


def _run_record(result: EvaluationResult) -> dict[str, Any]:
    corpus = result.corpus
    by_dataset = Counter(corpus.datasets[situation.match_id] for situation in corpus.situations)
    return {
        "config": asdict(result.config),
        "corpus": {
            "matches": {
                dataset: sorted(
                    match
                    for match, match_dataset in corpus.datasets.items()
                    if match_dataset == dataset
                )
                for dataset in dict.fromkeys(corpus.datasets.values())
            },
            "situations": len(corpus.situations),
            "situations_by_dataset": dict(by_dataset),
            "excluded": dict(corpus.excluded.most_common()),
        },
        "ranking_seconds": {
            method: round(seconds, 1) for method, seconds in result.ranking_seconds.items()
        },
        "classifier_seconds": {
            name: round(seconds, 1) for name, seconds in result.classifier_seconds.items()
        },
    }


def _draw_calibration(target_result: TargetResult, k: int) -> Figure:
    """Each method's reliability diagram at ``k``, for the target's last class."""

    last_class = len(target_result.target.classes) - 1
    curves = {}
    for method, scored in target_result.by_k[k].items():
        bins = calibration_bins(
            scored.forecasts.probs, scored.forecasts.y, last_class, n_bins=CALIBRATION_BINS
        )
        curves[method] = ReliabilityCurve(bins.mean_predicted, bins.observed_rate, bins.count)
    title = (
        f"Calibration, {target_result.target.name.replace('_', ' ')} (k = {k}). Diagonal = "
        "perfectly calibrated; dot size = number of forecasts in the bin"
    )
    return calibration_figure(curves, title)


def write_result(result: EvaluationResult, output_dir: Path) -> list[Path]:
    """Write the run's files to ``output_dir``; returns their paths.

    scores.csv        mean Brier / log-loss per target, method and k
    comparisons.csv   paired-bootstrap 95% intervals at the primary k
    calibration.png   reliability diagrams for the final-third target (if evaluated)
    run.json          the settings, the corpus, the ranking time per method and the
                      fitting time per classifier
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    written = [output_dir / "scores.csv", output_dir / "comparisons.csv"]
    write_scores_csv(
        written[0], {name: target_result.by_k for name, target_result in result.targets.items()}
    )
    write_comparisons_csv(
        written[1],
        {name: target_result.comparisons for name, target_result in result.targets.items()},
    )

    if CALIBRATION_TARGET in result.targets:
        path = output_dir / "calibration.png"
        figure = _draw_calibration(result.targets[CALIBRATION_TARGET], result.config.k)
        figure.savefig(path, dpi=CALIBRATION_DPI)
        written.append(path)

    path = output_dir / "run.json"
    path.write_text(json.dumps(_run_record(result), indent=2) + "\n")
    written.append(path)
    return written
