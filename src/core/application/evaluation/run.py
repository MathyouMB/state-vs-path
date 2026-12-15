"""One evaluation run, end to end: rank, fit the classifiers, forecast, score, compare.

    config = EvaluationConfig(methods=("ball", "multi_agent"))
    for label, corpus in runs_required(load_corpus(store, ["metrica", "pff"])):
        result = evaluate(corpus, config)

``run_records.write_result`` saves a result.

``runs_required`` applies D8: when SoccerTrack is in the corpus, every result is also
produced without it. Everything here is deterministic; ``workers`` and ``retriever`` only
change speed.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from distance_similarity_functions import EndState, spec_from_mapping
from situation_corpus import (
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    TARGET_NAMES,
    EvaluationCorpus,
    Target,
    targets,
)
from soccer_situation_domain import FRAME_SECONDS, PREFIX_SECONDS, situation_key

from .classifiers import CLASSIFIERS, classifier_forecasts, situation_features, summary_blocks
from .development_split import MATCH_SELECTIONS, MatchSelection
from .methods import BRUTE, METHODS, RETRIEVERS, Method, spec_method
from .protocol import Rankings
from .report import (
    Comparison,
    Scored,
    comparisons,
    forecast_all,
    score,
)
from .scoring import DEFAULT_BOOTSTRAP_RESAMPLES

K_GRID = (5, 10, 20, 40)  # a sensitivity check, never used to pick a k
MAX_NEIGHBOURS = 60  # > max(K_GRID), leaving room for neighbours with an undefined label
SOCCERTRACK = "soccertrack"
WITHOUT_SOCCERTRACK = "without_soccertrack"
MIN_SITUATION_SECONDS = 1.0


@dataclass(frozen=True)
class EvaluationConfig:
    """Every setting of a run. The defaults are the protocol in D6.

    ``situation_seconds`` is the length the corpus was cut at (``load_corpus``).
    ``last_seconds`` is how much of each situation's end a method compares, by method and to the
    nearest frame. A method it does not name keeps its default: 0.2 s for ``end_state``, the
    whole situation for the others. ``band_seconds`` is a DTW distance's band, by method and to
    the nearest frame: 0 compares frame t with frame t only. Unnamed, it is 0.4 s.
    ``matches`` says which matches the CLI evaluates (D39): all of them, or only the
    development or the test matches. ``distance_specs`` are more distances, as config mappings
    (``spec_from_mapping``); each is a method under its spec's name.
    """

    methods: tuple[str, ...] = tuple(METHODS)
    classifiers: tuple[str, ...] = tuple(CLASSIFIERS)
    targets: tuple[str, ...] = TARGET_NAMES
    situation_seconds: float = PREFIX_SECONDS
    last_seconds: dict[str, float] = field(default_factory=dict)
    band_seconds: dict[str, float] = field(default_factory=dict)
    matches: MatchSelection = "all"
    k: int = PRIMARY_K
    k_grid: tuple[int, ...] = K_GRID
    prior_strength: float = DEFAULT_PRIOR_STRENGTH
    max_neighbours: int = MAX_NEIGHBOURS
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    seed: int = 0
    workers: int = 1
    retriever: str = BRUTE
    distance_specs: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        clashes = [name for name in self.spec_methods if name in METHODS]
        if clashes or len(self.spec_methods) != len(self.distance_specs):
            raise ValueError(
                f"each distance spec needs a name of its own, not a built-in method's: {clashes}"
            )

        available = [*METHODS, *self.spec_methods]
        unknown = [method for method in self.methods if method not in available]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {available}")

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

        self._check_frames_and_matches()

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

    def _check_frames_and_matches(self) -> None:
        """Check ``last_seconds``, ``band_seconds`` and ``matches``."""

        for method, seconds in self.last_seconds.items():
            self._check_last_seconds(method, seconds)

        for method, seconds in self.band_seconds.items():
            self._check_band_seconds(method, seconds)

        if self.matches not in MATCH_SELECTIONS:
            raise ValueError(f"unknown matches {self.matches!r}; choose from {MATCH_SELECTIONS}")

    def _check_last_seconds(self, method: str, seconds: float) -> None:
        if method not in self.methods:
            raise ValueError(f"last_seconds: {method!r} is not one of this run's methods")
        if self.method(method).learned:
            raise ValueError(f"last_seconds: {method} always reads the whole situation")

        longest = round(self.situation_seconds / FRAME_SECONDS)
        spec = self.method(method).spec
        if spec is not None and isinstance(spec.time, EndState):
            longest -= spec.velocity_lag_frames  # the first averaged frame's velocity needs them

        if not FRAME_SECONDS <= seconds < math.inf or round(seconds / FRAME_SECONDS) > longest:
            raise ValueError(
                f"last_seconds: {method} takes {FRAME_SECONDS:g} to {longest * FRAME_SECONDS:g} "
                f"in situations of {self.situation_seconds:g} s, got {seconds:g}"
            )

    def _check_band_seconds(self, method: str, seconds: float) -> None:
        if method not in self.methods:
            raise ValueError(f"band_seconds: {method!r} is not one of this run's methods")
        if not self.method(method).has_band:
            raise ValueError(f"band_seconds: {method} has no DTW band")
        if not 0 <= seconds < math.inf:
            raise ValueError(f"band_seconds: {method} takes 0 or more seconds, got {seconds:g}")

    @property
    def spec_methods(self) -> dict[str, Method]:
        """The methods ``distance_specs`` describe, by name."""

        specs = [spec_from_mapping(mapping) for mapping in self.distance_specs]
        return {spec.name: spec_method(spec) for spec in specs}

    def method(self, name: str) -> Method:
        """The method called `name`: a built-in one, or one of ``distance_specs``."""

        return self.spec_methods[name] if name in self.spec_methods else METHODS[name]

    def band_frames(self, method: str) -> int | None:
        """The DTW band ``method`` uses, in frames; None: its default."""

        seconds = self.band_seconds.get(method)
        return None if seconds is None else round(seconds / FRAME_SECONDS)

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
        rankings[name] = config.method(name).rank(
            corpus,
            config.max_neighbours,
            config.workers,
            progress,
            RETRIEVERS[config.retriever](),
            config.last_frames(name),
            config.band_frames(name),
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
