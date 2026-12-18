"""``stratalign evaluate``: the predictive-validity evaluation (docs/decisions.md, D6).

    stratalign evaluate                                   # Metrica, IDSSE and PFF, every method
    stratalign evaluate --datasets metrica                # a quick run (~1 min)
    stratalign evaluate --methods ball interaction --targets final_third
    stratalign evaluate --situation-seconds 3             # the first 3 s of each possession
    stratalign evaluate --last-seconds ball=0.2 end_state=1   # compare only the situations' ends
    stratalign evaluate --band-seconds ball=0 multi_agent=0   # frame by frame, without DTW
    stratalign evaluate --matches development             # the 37 development matches only (D39, D57)
    stratalign evaluate --config runs/full.toml           # settings from a file
    stratalign evaluate --distance-specs ablation/*.json --methods ball   # distances as configs

Reads the prepared corpus (run ``stratalign prepare`` first). For every situation it
retrieves the k nearest situations from *other* matches with each method, forecasts
from their outcomes, and scores the forecasts against what happened. The classifier
baselines (``--classifiers``) forecast from the situation's features directly. SoccerTrack is
left out unless ``--datasets`` names it (D57); then the run is repeated without it (D8), into a
``without_soccertrack`` subfolder.

Each evaluation goes into a new timestamped folder, so nothing is overwritten::

    outputs/evaluations/2026-11-28_10-15-02/          (``--name full`` adds ``_full``)

with an ``evaluation.json`` describing it: status, start and end time, the command, the
git commit, package versions, the settings and a summary of each run
(``run_records``). ``--output-dir`` writes into one exact folder instead.

A ``--config`` file is TOML whose keys are the option names, for example::

    datasets = ["metrica", "idsse", "pff"]
    methods = ["ball", "multi_agent", "interaction"]
    workers = 14

Options given on the command line override the file. The settings actually used are
written to ``run.json`` next to the results.

``--distance-specs`` adds distances described by JSON config files (D53,
``docs/methods/distance_specs.md``), each a method under its config's name. ``stratalign spec
NAME`` prints a named method's config to start from. Given config files, a run compares only
them unless ``--methods`` names built-in methods too.

The work is done by ``evaluation.run``; this module only handles the command line.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from distance_similarity_functions import spec_from_mapping
from evaluation import (
    BRUTE,
    CLASSIFIERS,
    EVALUATED_DATASETS,
    K_GRID,
    MATCH_SELECTIONS,
    MAX_NEIGHBOURS,
    METHODS,
    RETRIEVERS,
    EvaluationConfig,
    evaluate,
    format_comparisons,
    format_table,
    runs_required,
    selected_matches,
)
from prepared_corpus import PreparedCorpus
from run_records import (
    COMPLETE,
    FAILED,
    INTERRUPTED,
    finish_record,
    git_state,
    run_summary,
    start_record,
    write_record,
    write_result,
)
from situation_corpus import CORPUS_DATASETS, PRIMARY_K, TARGET_NAMES, EvaluationCorpus, load_corpus
from visualization import evaluation_calibration

from .prepare import DEFAULT_CORPUS_DIR
from .run_folders import command_line, output_folder

DEFAULT_RUNS_DIR = Path("outputs") / "evaluations"
DEFAULT_WORKERS = max(1, (os.cpu_count() or 1) - 2)
PATH_OPTIONS = ("corpus", "runs_dir", "output_dir")
PROGRESS_EVERY = 250


def add_parser(commands: Any) -> None:
    """Register ``evaluate`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "evaluate",
        help="score how well retrieved precedents forecast what happens next",
        description=(
            "Leave-one-match-out evaluation: each situation's k nearest situations from "
            "other matches forecast its outcome, scored by Brier score and log-loss "
            "against the base rate and ball-only retrieval."
        ),
    )

    _add_data_options(parser)
    _add_method_options(parser)
    _add_protocol_options(parser)
    _add_speed_options(parser)
    parser.set_defaults(run=run, resolve=resolve, parser=parser)


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    """The config file, the corpus and datasets, and the folder the evaluation goes into."""

    data = parser.add_argument_group("data")
    data.add_argument("--config", type=Path, help="TOML file of option values (see --help)")

    data.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )

    data.add_argument(
        "--datasets",
        nargs="+",
        choices=list(CORPUS_DATASETS),
        default=list(EVALUATED_DATASETS),
        help="datasets to evaluate on (default: all but SoccerTrack, D57)",
    )

    data.add_argument(
        "--matches",
        choices=list(MATCH_SELECTIONS),
        default=EvaluationConfig.matches,
        help=(
            "which of the datasets' matches to evaluate: all, or only the development or the "
            "test matches (D39; default: all)"
        ),
    )

    data.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=(
            "where evaluations are kept; each gets a new timestamped folder in it "
            f"(default: {DEFAULT_RUNS_DIR})"
        ),
    )

    data.add_argument(
        "--name",
        help="a short label, added to the folder name and saved in evaluation.json",
    )

    data.add_argument(
        "--output-dir",
        type=Path,
        help="write into exactly this folder instead of a new one under --runs-dir",
    )


def _add_method_options(parser: argparse.ArgumentParser) -> None:
    """The retrieval methods and classifiers compared, their settings and the outcomes they
    forecast."""

    method = parser.add_argument_group("methods and targets")
    method.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=None,
        help="retrieval methods to compare (default: all, or none with --distance-specs)",
    )

    method.add_argument(
        "--distance-specs",
        nargs="+",
        type=Path,
        default=[],
        metavar="FILE",
        help=(
            "JSON files, each describing a distance to compare under its own name "
            "(`stratalign spec NAME` prints a named method's)"
        ),
    )

    method.add_argument(
        "--classifiers",
        nargs="*",
        choices=list(CLASSIFIERS),
        default=list(CLASSIFIERS),
        help="non-retrieval classifier baselines to compare; give none to skip (default: all)",
    )

    method.add_argument(
        "--targets",
        nargs="+",
        choices=list(TARGET_NAMES),
        default=list(TARGET_NAMES),
        help="outcomes to forecast (default: all)",
    )

    method.add_argument(
        "--last-seconds",
        nargs="+",
        metavar="METHOD=SECONDS",
        default=[],
        help=(
            "how much of each situation's end a method compares, to the nearest frame, for "
            "example ball=0.2 multi_agent=1 (default: 0.2 s for end_state, the whole situation "
            "for the others; play2vec always reads all of it)"
        ),
    )

    method.add_argument(
        "--band-seconds",
        nargs="+",
        metavar="METHOD=SECONDS",
        default=[],
        help=(
            "a DTW distance's band, to the nearest frame, for example ball=0 multi_agent=0, "
            "where 0 compares frame t with frame t only, without DTW (default: 0.4 s; "
            "end_state and play2vec have none)"
        ),
    )


def _add_protocol_options(parser: argparse.ArgumentParser) -> None:
    """The evaluation protocol's settings (D6): the situations' length, k, the prior and the
    bootstrap."""

    protocol = parser.add_argument_group("protocol (defaults are fixed in advance, D6)")
    protocol.add_argument(
        "--situation-seconds",
        type=float,
        default=EvaluationConfig.situation_seconds,
        help=(
            "how much of each possession's start is compared; the outcomes are what follows "
            f"it, and shorter possessions are left out (default: "
            f"{EvaluationConfig.situation_seconds:g})"
        ),
    )

    protocol.add_argument(
        "--k", type=int, default=PRIMARY_K, help=f"primary k (default: {PRIMARY_K})"
    )

    protocol.add_argument(
        "--k-grid",
        type=int,
        nargs="+",
        default=list(K_GRID),
        help=f"k values reported as a sensitivity check (default: {' '.join(map(str, K_GRID))})",
    )

    protocol.add_argument(
        "--prior-strength",
        type=float,
        default=EvaluationConfig.prior_strength,
        help=(
            "pseudo-observations shrinking each forecast toward the base rate "
            f"(default: {EvaluationConfig.prior_strength})"
        ),
    )

    protocol.add_argument(
        "--max-neighbours",
        type=int,
        default=MAX_NEIGHBOURS,
        help=f"neighbours ranked per query; must exceed every k (default: {MAX_NEIGHBOURS})",
    )

    protocol.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=EvaluationConfig.bootstrap_resamples,
        help=(
            "paired-bootstrap resamples per comparison "
            f"(default: {EvaluationConfig.bootstrap_resamples})"
        ),
    )

    protocol.add_argument(
        "--seed",
        type=int,
        default=EvaluationConfig.seed,
        help=f"bootstrap seed (default: {EvaluationConfig.seed})",
    )


def _add_speed_options(parser: argparse.ArgumentParser) -> None:
    """How the ranking is run, which never changes the results."""

    speed = parser.add_argument_group("speed")
    speed.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"processes for ranking; results are identical (default: {DEFAULT_WORKERS})",
    )

    speed.add_argument(
        "--retriever",
        choices=list(RETRIEVERS),
        default=BRUTE,
        help=(
            "how neighbours are found; results are identical: 'cascade' skips candidates "
            "a lower bound rules out (every method but end_state and play2vec) "
            f"(default: {BRUTE})"
        ),
    )


def config_file_defaults(path: Path, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Option values from a TOML file, keyed like argparse destinations."""

    with path.open("rb") as handle:
        values = tomllib.load(handle)

    not_settings = {"help", "config", "run", "resolve", "parser"}
    known = {action.dest for action in parser._actions} - not_settings
    defaults = {key.replace("-", "_"): value for key, value in values.items()}
    unknown = sorted(set(defaults) - known)
    if unknown:
        raise SystemExit(f"{path}: unknown options {unknown}; choose from {sorted(known)}")

    for key in PATH_OPTIONS:
        if key in defaults:
            defaults[key] = Path(defaults[key])

    return defaults


def resolve(args: argparse.Namespace, argv: Sequence[str]) -> argparse.Namespace:
    """Re-parse with the config file's values as defaults, so the command line wins.

    ``argv`` is the whole command line, starting with the subcommand's name.
    """

    if args.config is None:
        return args

    parser: argparse.ArgumentParser = args.parser
    parser.set_defaults(**config_file_defaults(args.config, parser))
    return parser.parse_args(list(argv)[list(argv).index(args.command) + 1 :])


def seconds_by_method(settings: Sequence[str], option: str) -> dict[str, float]:
    """An option's values by method, from ``["ball=0.2", "end_state=1"]``."""

    seconds = {}
    for setting in settings:
        method, _, value = setting.partition("=")
        try:
            seconds[method] = float(value)
        except ValueError:
            raise ValueError(f"{option}: expected METHOD=SECONDS, got {setting!r}") from None

    return seconds


def read_distance_specs(paths: Sequence[Path]) -> tuple[dict[str, object], ...]:
    """The config mappings in JSON files; a ``ValueError`` naming a file that is not one."""

    specs = []
    for path in paths:
        mapping = json.loads(Path(path).read_text())
        if not isinstance(mapping, dict):
            raise ValueError(
                f"{path}: a distance spec is a JSON object, got {type(mapping).__name__}"
            )

        try:
            spec_from_mapping(mapping)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None

        specs.append(mapping)

    return tuple(specs)


def to_config(args: argparse.Namespace) -> EvaluationConfig:
    distance_specs = read_distance_specs(args.distance_specs)
    named = args.methods if args.methods is not None else [] if distance_specs else list(METHODS)
    spec_names = [str(spec["name"]) for spec in distance_specs]

    return EvaluationConfig(
        distance_specs=distance_specs,
        methods=(*named, *spec_names),
        classifiers=tuple(args.classifiers),
        targets=tuple(args.targets),
        situation_seconds=args.situation_seconds,
        last_seconds=seconds_by_method(args.last_seconds, "--last-seconds"),
        band_seconds=seconds_by_method(args.band_seconds, "--band-seconds"),
        matches=args.matches,
        k=args.k,
        k_grid=tuple(args.k_grid),
        prior_strength=args.prior_strength,
        max_neighbours=args.max_neighbours,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        workers=args.workers,
        retriever=args.retriever,
    )


def _print_corpus(label: str, corpus: EvaluationCorpus) -> None:
    title = "Corpus" if not label else f"Corpus {label.replace('_', ' ')}"
    print(f"\n{title}: {len(corpus.situations)} situations from {len(corpus.matches)} matches")
    for reason, count in corpus.excluded.most_common():
        print(f"  excluded  {count:>5}  {reason}")


def _progress_printer() -> Callable[[str, int, int], None]:
    starts: dict[str, float] = {}

    def report(method: str, done: int, total: int) -> None:
        start = starts.setdefault(method, time.perf_counter())
        if done == total or done % PROGRESS_EVERY == 0:
            print(f"  {method:<30} {done:>5}/{total}  ({time.perf_counter() - start:.0f}s)")

    return report


def _start_evaluation(
    args: argparse.Namespace, config: EvaluationConfig
) -> tuple[Path, dict[str, Any]]:
    """The evaluation's folder and its record, written there with the status ``running``."""

    folder = output_folder(args)
    record = start_record(
        folder,
        name=args.name,
        command=command_line(args, "evaluate"),
        corpus_dir=args.corpus,
        datasets=args.datasets,
        config=config,
        git=git_state(),
    )

    write_record(folder, record)
    print(f"Writing this evaluation to {folder}")
    if record["git"] and record["git"]["dirty"]:
        print("  note: the working tree has uncommitted changes (recorded in evaluation.json)")

    return folder, record


def _evaluate_run(
    label: str,
    corpus: EvaluationCorpus,
    config: EvaluationConfig,
    folder: Path,
    record: dict[str, Any],
) -> None:
    """Evaluate one of ``runs_required``'s runs, print its scores, save it into its folder
    and add it to the record."""

    _print_corpus(label, corpus)
    print("\nRanking precedents (other matches only):")
    result = evaluate(corpus, config, on_progress=_progress_printer())
    for target_result in result.targets.values():
        print(format_table(target_result.target, target_result.by_k, config.k))
        print(format_comparisons(target_result.comparisons))

    output_dir = folder / label if label else folder
    written = write_result(result, evaluation_calibration(result), output_dir)
    record["runs"].append(run_summary(label, result))
    write_record(folder, record)
    print(f"\nSaved {', '.join(path.name for path in written)} to {output_dir}")


def run(args: argparse.Namespace) -> int:
    config = to_config(args)  # validate the settings before any slow work

    print(f"Loading the prepared corpus ({', '.join(args.datasets)}) from {args.corpus}")
    print(f"Situations: the first {config.situation_seconds:g} s of each possession")
    corpus = load_corpus(PreparedCorpus(args.corpus), args.datasets, config.situation_seconds)
    corpus = selected_matches(corpus, config.matches)
    if config.matches != "all":
        print(f"Matches: the {config.matches} matches only (D39)")

    folder, record = _start_evaluation(args, config)
    try:
        for label, run_corpus in runs_required(corpus):
            _evaluate_run(label, run_corpus, config, folder, record)
    except KeyboardInterrupt:
        write_record(folder, finish_record(record, INTERRUPTED))
        raise
    except BaseException as error:
        write_record(folder, finish_record(record, FAILED, f"{type(error).__name__}: {error}"))
        raise

    write_record(folder, finish_record(record, COMPLETE))
    print(f"\nEvaluation complete: {folder}")
    return 0
