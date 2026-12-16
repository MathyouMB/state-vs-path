"""``stratalign feature-ablation``: E4, the tactical feature ablation
(``experiments/e4/PROTOCOL.md``).

    stratalign feature-ablation develop --configurations current_state history_state
    stratalign feature-ablation develop --configurations trajectory
    stratalign feature-ablation freeze          # the selected configs and E4d's plan
    stratalign feature-ablation benchmark       # E4d, on the test matches
    stratalign feature-ablation figures

``develop`` runs E4a, E4b and E4c on the development matches for each temporal
configuration: the references, every trial's config, then forward selection. Every config's
per-situation scores are cached (``--cache-dir``), so a run that stops resumes where it was,
and a config shared between stages or configurations is scored once. ``freeze`` writes
``frozen.json`` from the three selections; ``benchmark`` scores it on the test matches and
nothing else.

The work is done by ``evaluation`` (``feature_taxonomy``, ``ablation_configs``,
``ablation_scoring``, ``forward_selection``); this module runs it and writes the files.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from distance_similarity_functions import FeatureTable
from evaluation import (
    EVALUATED_DATASETS,
    METHODS,
    TEMPORAL_CONFIGURATIONS,
    AblationConfig,
    BenchmarkEntry,
    ConfigScores,
    MatchSelection,
    SelectionHistory,
    TemporalConfiguration,
    Trial,
    ablation_config,
    benchmark_entries,
    category_of,
    category_trials,
    check_taxonomy,
    corpus_feature_table,
    forward_selection,
    gain_differences,
    group_trials,
    mean_brier_gain,
    reference_configs,
    same_population,
    score_config,
    scores_from_rankings,
    selected_matches,
    selection_score,
    selection_score_difference,
    summaries,
    undefined_situations,
    unique_configs,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, CascadeRetriever, Retriever
from prepared_corpus import PreparedCorpus
from run_records import (
    ScoreCache,
    git_state,
    read_json,
    read_rows,
    versions,
    write_json,
    write_rows,
)
from situation_corpus import TARGET_NAMES, EvaluationCorpus, load_corpus
from visualization import ablation_figures

from .evaluate import DEFAULT_WORKERS
from .prepare import DEFAULT_CORPUS_DIR
from .spec import config_text

DEFAULT_RESULTS_DIR = Path("experiments") / "e4" / "results"
DEFAULT_CACHE_DIR = Path("outputs") / "experiments" / "e4_cache"
SITUATION_SECONDS = 5.0
MAX_NEIGHBOURS = 60
FROZEN_FILE = "frozen.json"
FIGURE_DPI = 200
STEPS = ("develop", "freeze", "benchmark", "figures")
STAGES = ("a", "b", "c")
INELIGIBLE, UNSUPPORTED, EVALUATED = "ineligible", "unsupported", "evaluated"
DEVELOPMENT: MatchSelection = "development"
TEST: MatchSelection = "test"


def add_parser(commands: Any) -> None:
    """Register ``feature-ablation`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "feature-ablation",
        help="E4: which tactical feature groups contribute to predictive validity",
        description=(
            "Experiment E4 (experiments/e4/PROTOCOL.md): category and group contributions, "
            "forward selection on the development matches, and the frozen benchmark on the "
            "test matches."
        ),
    )

    parser.add_argument("step", choices=STEPS, help="what to run")

    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=list(TEMPORAL_CONFIGURATIONS),
        default=list(TEMPORAL_CONFIGURATIONS),
        help="temporal configurations to develop (default: all three)",
    )

    parser.add_argument(
        "--stages", nargs="+", choices=STAGES, default=list(STAGES), help="E4a, E4b and E4c"
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"where results, configs and figures go (default: {DEFAULT_RESULTS_DIR})",
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"each config's per-situation scores, for resuming (default: {DEFAULT_CACHE_DIR})",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"processes; results are identical (default: {DEFAULT_WORKERS})",
    )
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    check_taxonomy()

    steps: dict[str, Callable[[argparse.Namespace], None]] = {
        "develop": develop,
        "freeze": freeze,
        "benchmark": benchmark,
        "figures": figures,
    }
    steps[args.step](args)
    return 0


@dataclass(frozen=True)
class Unsupported:
    """A config whose distance is undefined: why, and for how many situations."""

    reason: str
    situations: int


type Result = ConfigScores | Unsupported


class Scorer:
    """Scores configs on one corpus from its feature table, through a cache, and writes each
    config it meets as a JSON file."""

    def __init__(
        self,
        corpus: EvaluationCorpus,
        table: FeatureTable,
        cache: ScoreCache,
        configs_dir: Path,
        workers: int,
    ) -> None:
        self.corpus = corpus
        self.tables = {"trajectory": table, "last_frame": table.last(1)}
        self.cache = cache
        self.configs_dir = configs_dir
        self.workers = workers
        self.scored: dict[str, ConfigScores] = {}

    def result(self, config: AblationConfig) -> Result:
        self.write_config(config)

        cached = self.cache.load(config.key)
        if cached is not None:
            self.scored[config.key] = cached
            return cached

        unsupported = self.cache.load_unsupported(config.key)
        if unsupported is not None:
            return Unsupported(unsupported["reason"], unsupported["undefined_situations"])

        return self.score(config)

    def score(self, config: AblationConfig) -> Result:
        try:
            spec = config.spec()
        except ValueError as error:
            self.cache.save_unsupported(config.key, str(error), len(self.corpus.situations))
            return Unsupported(str(error), len(self.corpus.situations))

        table = self.tables[config.comparison]
        undefined = undefined_situations(spec, table)
        if undefined:
            reason = "some compared frame has no defined group"
            self.cache.save_unsupported(config.key, reason, len(undefined))
            return Unsupported(reason, len(undefined))

        start = time.perf_counter()
        scores = score_config(spec, self.corpus, table, retriever(config), self.workers)
        self.cache.save(config.key, scores)
        self.scored[config.key] = scores

        print(
            f"  scored {config.key:32} {len(config.groups):2} groups  "
            f"{time.perf_counter() - start:6.1f}s  skill {selection_score(scores):+.4f}",
            flush=True,
        )
        return scores

    def scores(self, config: AblationConfig) -> ConfigScores:
        """The scores of a config that must be supported, as every one with the ball is."""

        result = self.result(config)
        if isinstance(result, Unsupported):
            raise RuntimeError(f"{config.key} ({config.groups}) is unsupported: {result.reason}")
        return result

    def write_config(self, config: AblationConfig) -> None:
        path = self.configs_dir / f"{config.key}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(config_text(config.mapping()) + "\n")


def retriever(config: AblationConfig) -> Retriever:
    """The cascade for trajectories, where its lower bounds save time; brute force for one
    frame. Both rank identically."""

    return CascadeRetriever() if config.comparison == "trajectory" else BruteForceRetriever()


def load_matches(args: argparse.Namespace, selection: MatchSelection) -> EvaluationCorpus:
    corpus = load_corpus(PreparedCorpus(args.corpus), EVALUATED_DATASETS, SITUATION_SECONDS)
    chosen = selected_matches(corpus, selection)
    print(f"{selection}: {len(chosen.matches)} matches, {len(chosen.situations)} situations")
    return chosen


def population(corpus: EvaluationCorpus) -> dict[str, Any]:
    """How many matches and situations each dataset gives, and what was left out."""

    matches = Counter(corpus.datasets[match] for match in corpus.matches)
    situations = Counter(corpus.datasets[item.match_id] for item in corpus.situations)

    return {
        "matches": len(corpus.matches),
        "situations": len(corpus.situations),
        "by_dataset": {
            dataset: {"matches": matches[dataset], "situations": situations[dataset]}
            for dataset in sorted(matches)
        },
        "excluded": dict(corpus.excluded),
    }


def scorer_for(
    args: argparse.Namespace, selection: MatchSelection
) -> tuple[Scorer, EvaluationCorpus]:
    corpus = load_matches(args, selection)

    start = time.perf_counter()
    table = corpus_feature_table(corpus, args.workers)
    print(f"feature table: {len(table.names)} features in {time.perf_counter() - start:.0f}s")

    scorer = Scorer(
        corpus,
        table,
        ScoreCache(args.cache_dir / selection),
        args.results_dir / "configs",
        args.workers,
    )
    return scorer, corpus


def develop(args: argparse.Namespace) -> None:
    scorer, corpus = scorer_for(args, DEVELOPMENT)
    record = run_record(args, corpus)

    for name in args.configurations:
        configuration = TEMPORAL_CONFIGURATIONS[name]
        folder = args.results_dir / "development" / name
        print(f"\n== {name}", flush=True)

        references = reference_configs(configuration)
        trials = [
            *(category_trials(configuration) if "a" in args.stages else []),
            *(group_trials(configuration) if "b" in args.stages else []),
        ]
        planned = [*references.values(), *[trial.config for trial in trials if trial.config]]
        for config in unique_configs(planned):
            scorer.result(config)

        write_rows(folder / "references.csv", reference_rows(name, references, scorer))
        if trials:
            write_rows(folder / "trials.csv", trial_rows(trials, scorer))

        if "c" in args.stages:
            history = select(configuration, scorer)
            write_json(folder / "selection.json", selection_record(history))
            write_rows(folder / "candidates.csv", candidate_rows(history, configuration, scorer))
            print(f"selected: {', '.join(history.selected)} ({history.stopping_reason})")

    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    record["same_population"] = same_population(list(scorer.scored.values()))
    name = "_".join(args.configurations)
    write_json(args.results_dir / "development" / f"run_{name}.json", record)


def select(configuration: TemporalConfiguration, scorer: Scorer) -> SelectionHistory:
    """E4c's forward selection within ``configuration``, scored through the cache."""

    def evaluate(groups: tuple[str, ...]) -> ConfigScores:
        return scorer.scores(ablation_config(groups, configuration))

    return forward_selection(configuration.name, configuration.eligible_groups, evaluate)


def run_record(args: argparse.Namespace, corpus: EvaluationCorpus) -> dict[str, Any]:
    return {
        "step": args.step,
        "configurations": args.configurations,
        "stages": args.stages,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": git_state(),
        "versions": versions(),
        "corpus_dir": str(args.corpus),
        "population": population(corpus),
        "workers": args.workers,
    }


SCORE_COLUMNS = (
    "situations",
    "brier",
    "log_loss",
    "base_brier",
    "base_log_loss",
    "brier_gain",
    "log_loss_gain",
    "brier_skill",
    "selection_score",
    "mean_brier_gain",
)
CONTRIBUTION_COLUMNS = tuple(
    f"contribution_{metric}{suffix}"
    for metric in ("brier", "log_loss", "selection_score")
    for suffix in ("", "_low", "_high")
)


def metric_columns(result: Result | None) -> list[dict[str, object]]:
    """One set of score columns per target, empty for a config that was not scored."""

    if not isinstance(result, ConfigScores):
        return [{"target": target} for target in TARGET_NAMES]

    skill, gain = selection_score(result), mean_brier_gain(result)
    return [
        {
            "target": summary.target,
            "situations": summary.situations,
            "brier": summary.brier,
            "log_loss": summary.log_loss,
            "base_brier": summary.base_brier,
            "base_log_loss": summary.base_log_loss,
            "brier_gain": summary.brier_gain,
            "log_loss_gain": summary.log_loss_gain,
            "brier_skill": summary.brier_skill,
            "selection_score": skill,
            "mean_brier_gain": gain,
        }
        for summary in summaries(result)
    ]


def score_values(columns: dict[str, object]) -> dict[str, object]:
    return {column: columns.get(column, "") for column in ("target", *SCORE_COLUMNS)}


def config_columns(config: AblationConfig | None) -> dict[str, object]:
    if config is None:
        return {"config": "", "groups": "", "n_groups": 0, "n_features": 0}

    return {
        "config": config.key,
        "groups": "+".join(config.groups),
        "n_groups": len(config.groups),
        "n_features": config.feature_count,
    }


def status(result: Result | None) -> str:
    if result is None:
        return INELIGIBLE
    return UNSUPPORTED if isinstance(result, Unsupported) else EVALUATED


def reference_rows(
    configuration: str, references: dict[str, AblationConfig], scorer: Scorer
) -> list[dict[str, object]]:
    rows = []
    for label, config in references.items():
        result = scorer.result(config)
        rows += [
            {
                "configuration": configuration,
                "reference": label,
                **config_columns(config),
                "status": status(result),
                **score_values(columns),
            }
            for columns in metric_columns(result)
        ]

    return rows


def contributions(
    trial: Trial, result: ConfigScores, scorer: Scorer
) -> dict[str, dict[str, float]]:
    """The trial's contribution by target: additive = gain(trial) − gain(ball-only), removal =
    gain(full) − gain(trial), with match-level intervals; empty for a standalone trial."""

    if trial.reference is None:
        return {}

    configuration = TEMPORAL_CONFIGURATIONS[trial.configuration]
    reference = scorer.scores(ablation_config(trial.reference, configuration))
    with_subject, without_subject = (
        (result, reference) if trial.mode == "additive" else (reference, result)
    )

    by_target: dict[str, dict[str, float]] = {}
    for difference in gain_differences(with_subject, without_subject):
        columns = by_target.setdefault(difference.target, {})
        columns[f"contribution_{difference.metric}"] = difference.interval.mean
        columns[f"contribution_{difference.metric}_low"] = difference.interval.low
        columns[f"contribution_{difference.metric}_high"] = difference.interval.high

    skill = selection_score_difference(with_subject, without_subject)
    for columns in by_target.values():
        columns["contribution_selection_score"] = skill.mean
        columns["contribution_selection_score_low"] = skill.low
        columns["contribution_selection_score_high"] = skill.high

    return by_target


def trial_rows(trials: Sequence[Trial], scorer: Scorer) -> list[dict[str, object]]:
    rows = []
    for trial in trials:
        result = None if trial.config is None else scorer.result(trial.config)
        contributed = (
            contributions(trial, result, scorer) if isinstance(result, ConfigScores) else {}
        )
        unsupported = result if isinstance(result, Unsupported) else None

        for columns in metric_columns(result):
            target = str(columns["target"])
            rows.append(
                {
                    "stage": "E4a" if trial.level == "category" else "E4b",
                    "configuration": trial.configuration,
                    "level": trial.level,
                    "subject": trial.subject,
                    "category": (
                        trial.subject if trial.level == "category" else category_of(trial.subject)
                    ),
                    "mode": trial.mode,
                    **config_columns(trial.config),
                    "status": status(result),
                    "reason": "" if unsupported is None else unsupported.reason,
                    "undefined_situations": "" if unsupported is None else unsupported.situations,
                    **score_values(columns),
                    **{
                        column: contributed.get(target, {}).get(column, "")
                        for column in CONTRIBUTION_COLUMNS
                    },
                }
            )

    return rows


def selection_record(history: SelectionHistory) -> dict[str, Any]:
    return {
        "configuration": history.configuration,
        "selected": list(history.selected),
        "score": history.score,
        "stopping_reason": history.stopping_reason,
        "iterations": [
            {
                "iteration": iteration.number,
                "selected_before": list(iteration.selected_before),
                "score_before": iteration.score_before,
                "remaining": sorted(candidate.group for candidate in iteration.candidates),
                "candidates": [
                    {"group": candidate.group, "score": candidate.score}
                    for candidate in iteration.candidates
                ],
                "winner": iteration.winner.group,
                "improvement": iteration.improvement.mean,
                "improvement_low": iteration.improvement.low,
                "improvement_high": iteration.improvement.high,
                "accepted": iteration.accepted,
                "selected_after": list(iteration.selected_after),
            }
            for iteration in history.iterations
        ],
    }


def candidate_rows(
    history: SelectionHistory, configuration: TemporalConfiguration, scorer: Scorer
) -> list[dict[str, object]]:
    rows = []
    for iteration in history.iterations:
        for rank, candidate in enumerate(iteration.candidates, start=1):
            config = ablation_config(candidate.groups, configuration)
            won = candidate.group == iteration.winner.group

            rows += [
                {
                    "configuration": history.configuration,
                    "iteration": iteration.number,
                    "candidate": candidate.group,
                    "rank": rank,
                    "winner": won,
                    "accepted": won and iteration.accepted,
                    **config_columns(config),
                    **score_values(columns),
                }
                for columns in metric_columns(scorer.scores(config))
            ]

    return rows


def freeze(args: argparse.Namespace) -> None:
    """Write ``frozen.json``: the three selected compositions and every E4d entry."""

    selected = {}
    for name in TEMPORAL_CONFIGURATIONS:
        path = args.results_dir / "development" / name / "selection.json"
        if not path.exists():
            raise SystemExit(f"{name} has no selection yet: run develop first ({path})")
        selected[name] = tuple(read_json(path)["selected"])

    entries = benchmark_entries(selected)
    for entry in entries:
        if entry.config is not None:
            config_path = args.results_dir / "configs" / f"{entry.config.key}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(config_text(entry.config.mapping()) + "\n")

    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": git_state(),
        "selected": {name: list(groups) for name, groups in selected.items()},
        "entries": [entry_record(entry) for entry in entries],
    }
    write_json(args.results_dir / FROZEN_FILE, frozen)
    print(f"froze {len(entries)} benchmark entries in {args.results_dir / FROZEN_FILE}")


def entry_record(entry: BenchmarkEntry) -> dict[str, Any]:
    return {
        "table": entry.table,
        "label": entry.label,
        "temporal": entry.temporal,
        "method": entry.method,
        "config": None if entry.config is None else entry.config.key,
        "groups": None if entry.config is None else list(entry.config.groups),
    }


def benchmark(args: argparse.Namespace) -> None:
    """E4d on the test matches, from ``frozen.json`` alone."""

    frozen = read_json(args.results_dir / FROZEN_FILE)
    selected = {name: tuple(groups) for name, groups in frozen["selected"].items()}
    entries = benchmark_entries(selected)
    if [entry_record(entry) for entry in entries] != frozen["entries"]:
        raise SystemExit("frozen.json does not match the benchmark its selections define")

    scorer, corpus = scorer_for(args, TEST)
    results: dict[str, ConfigScores] = {}
    for entry in entries:
        if entry.label not in results:
            results[entry.label] = entry_scores(entry, scorer, corpus, args.workers)

    rows = [
        {
            "table": entry.table,
            "representation": entry.label,
            "temporal": entry.temporal,
            **config_columns(entry.config),
            **score_values(columns),
        }
        for entry in entries
        for columns in metric_columns(results[entry.label])
    ]

    folder = args.results_dir / "test"
    write_rows(folder / "benchmark.csv", rows)
    write_rows(folder / "comparisons.csv", comparison_rows(results))
    record = run_record(args, corpus)
    record["same_population"] = same_population(list(results.values()))
    write_json(folder / "run.json", record)


def entry_scores(
    entry: BenchmarkEntry, scorer: Scorer, corpus: EvaluationCorpus, workers: int
) -> ConfigScores:
    if entry.config is not None:
        return scorer.scores(entry.config)

    assert entry.method is not None  # an entry has a config or a method
    start = time.perf_counter()
    rankings = METHODS[entry.method].rank(
        corpus, MAX_NEIGHBOURS, workers, retriever=BruteForceRetriever()
    )
    seconds = time.perf_counter() - start

    print(f"  ranked {entry.method} in {seconds:.0f}s", flush=True)
    return scores_from_rankings(rankings, corpus, seconds)


SELECTED = ("selected_current_state", "selected_history_state", "selected_trajectory")
COMPOSITIONS = ("ball_only", "original_multi_agent", *SELECTED)

# E4d's primary comparisons: (the representation, what it is compared with).
PRIMARY_COMPARISONS = (
    ("selected_current_state", "ball_only@last_frame"),
    ("selected_history_state", "ball_only@last_frame"),
    ("selected_trajectory", "ball_only@trajectory"),
    ("selected_current_state", "full_current_state"),
    ("selected_history_state", "full_history_state"),
    ("selected_trajectory", "full_trajectory"),
    *((selected, "original_multi_agent") for selected in SELECTED),
    *((f"{name}@last_frame", f"{name}@trajectory") for name in COMPOSITIONS),
    ("selected_current_state+historical", "selected_current_state"),
    ("selected_history_state", "selected_history_state-historical"),
)


def comparison_rows(results: dict[str, ConfigScores]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for representation, baseline in PRIMARY_COMPARISONS:
        first, second = results[representation], results[baseline]
        intervals = [
            (difference.target, f"{difference.metric}_gain", difference.interval)
            for difference in gain_differences(first, second)
        ]
        intervals.append(("macro", "selection_score", selection_score_difference(first, second)))

        rows += [
            {
                "representation": representation,
                "baseline": baseline,
                "target": target,
                "metric": metric,
                "difference": interval.mean,
                "low": interval.low,
                "high": interval.high,
            }
            for target, metric, interval in intervals
        ]

    return rows


def figures(args: argparse.Namespace) -> None:
    folder = args.results_dir / "development"
    names = list(TEMPORAL_CONFIGURATIONS)

    trials = [row for name in names for row in rows_if(folder / name / "trials.csv")]
    references = [row for name in names for row in rows_if(folder / name / "references.csv")]
    candidates = [row for name in names for row in rows_if(folder / name / "candidates.csv")]
    selections = {
        name: read_json(folder / name / "selection.json")
        for name in names
        if (folder / name / "selection.json").exists()
    }

    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in ablation_figures(trials, references, selections, candidates).items():
        for extension in ("png", "pdf"):
            path = figures_dir / f"{name}.{extension}"
            figure.savefig(path, dpi=FIGURE_DPI, facecolor=figure.get_facecolor())
        print(f"wrote {figures_dir / name}.png and .pdf")


def rows_if(path: Path) -> list[dict[str, str]]:
    return read_rows(path) if path.exists() else []
