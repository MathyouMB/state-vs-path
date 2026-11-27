#!/usr/bin/env python3
"""Predictive-validity pilot: do retrieved precedents forecast what happens next?

For every 5 s situation, retrieve its k nearest situations from the *other* matches
with each distance function, turn their outcomes into a forecast, and score it with
Brier score and log-loss against what actually happened (docs/decisions.md, D6).
Methods are compared against the global base rate and against ball-only retrieval;
the interaction-aware distance is also ablated one interaction group at a time.

Outputs (in --output-dir, default outputs/evaluation/):
    scores.csv        mean Brier / log-loss per target, method and k
    comparisons.csv   paired-bootstrap 95% intervals at the primary k
    calibration.png   reliability diagrams for the final-third target

k: the primary k is fixed in advance (PRIMARY_K); the other values in K_GRID are a
sensitivity check, not a search, so no k is chosen by looking at test scores.

Data: --datasets picks the corpus (default: Metrica only). For example,
``--datasets metrica idsse pff`` evaluates every loadable match of the three datasets.
Ranking is the slow step; --workers spreads it over processes (identical results).

Usage:
    uv run python -B scripts/evaluate_retrieval.py
    uv run python -B scripts/evaluate_retrieval.py --methods ball multi_agent
    uv run python -B scripts/evaluate_retrieval.py --datasets metrica idsse pff --workers 14
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from dataset_loaders import idsse, pff
from dataset_loaders.metrica import MetricaMatch, load_match
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.interaction import (
    InteractionAwareDistance,
    InteractionWeights,
)
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.prediction import DEFAULT_PRIOR_STRENGTH
from evaluation.protocol import (
    Forecasts,
    Key,
    Rankings,
    Target,
    base_rate_forecasts,
    cross_match_rankings,
    key_of,
    precedent_forecasts,
)
from evaluation.scoring import (
    BootstrapInterval,
    brier_scores,
    calibration_bins,
    log_losses,
    paired_bootstrap,
)
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from pitch_orientation.attacking_direction import infer_attacking_directions, normalize_window
from segmentation.outcomes import label_window
from segmentation.possessions import SituationWindow, extract_situations, segment_possessions
from soccer_situation_domain.events import NextAction, PossessionEnd, SituationOutcome

ROOT = Path(__file__).resolve().parents[1]
GAMES_DIR = ROOT / "data" / "raw" / "metrica" / "data"
GAMES = ("Sample_Game_1", "Sample_Game_2")
IDSSE_DIR = ROOT / "data" / "raw" / "idsse"
PFF_DIR = ROOT / "data" / "raw" / "pff-world-cup-2022"
DATASETS = ("metrica", "idsse", "pff")
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "evaluation"

PRIMARY_K = 20
K_GRID = (5, 10, 20, 40)
RANKED_NEIGHBOURS = 60  # > max(K_GRID), leaving room for neighbours with an undefined label
BASE = "base_rate"
METHODS = (
    "ball",
    "multi_agent",
    "interaction",
    "interaction_no_pressure",
    "interaction_no_support",
    "interaction_no_closing_speed",
)
ABLATIONS = {m: "interaction" for m in METHODS if m.startswith("interaction_no_")}

INK, MUTED, GRID, CURVE = "#262624", "#6b6a65", "#e4e2dc", "#2a78d6"


# --- data --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Corpus:
    windows: tuple[SituationWindow, ...]
    outcomes: dict[Key, SituationOutcome]
    teams: dict[Key, str]
    excluded: Counter[str]


def load_matches(datasets: Sequence[str], games_dir: Path = GAMES_DIR) -> Iterator[MetricaMatch]:
    """Every loadable match of the chosen datasets, one at a time."""

    for dataset in datasets:
        if dataset == "metrica":
            yield from (load_match(games_dir / game) for game in GAMES)
        elif dataset == "idsse":
            yield from (idsse.load_match(IDSSE_DIR, m) for m in idsse.list_matches(IDSSE_DIR))
        elif dataset == "pff":
            yield from (pff.load_match(PFF_DIR, m) for m in pff.list_matches(PFF_DIR))
        else:
            raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")


def build_corpus(games_dir: Path, games: Sequence[str]) -> Corpus:
    """The Metrica corpus: oriented, labelled situations with complete tracking."""

    return corpus_from(load_match(games_dir / game) for game in games)


def corpus_from(matches: Iterable[MetricaMatch], progress: bool = False) -> Corpus:
    """Oriented, labelled situations with complete tracking, plus why others were left out."""

    windows: list[SituationWindow] = []
    excluded: Counter[str] = Counter()
    start = time.perf_counter()
    for match in matches:
        if progress:
            print(f"  loaded {match.match_id:<16} ({time.perf_counter() - start:.0f}s)")
        directions = infer_attacking_directions(match.tracking)
        extraction = extract_situations(segment_possessions(match))
        excluded.update(f"rejected by extraction: {r}" for r in extraction.rejections.elements())
        windows += [normalize_window(w, directions) for w in extraction.windows]

    teams = {key_of(w.situation): w.segment.possession.team_id for w in windows}
    interaction = InteractionAwareDistance(teams)  # also computes the multi-agent features
    kept: list[SituationWindow] = []
    outcomes: dict[Key, SituationOutcome] = {}
    for w in windows:
        outcome = label_window(w)
        if outcome is None:
            excluded["possession ended inside the 5 s window"] += 1
            continue
        try:
            interaction.features(w.situation)
        except ValueError as error:  # incomplete tracking: every method must see the same set
            excluded[f"incomplete tracking: {type(error).__name__}"] += 1
            continue
        kept.append(w)
        outcomes[key_of(w.situation)] = outcome
    return Corpus(tuple(kept), outcomes, teams, excluded)


def targets(outcomes: dict[Key, SituationOutcome]) -> list[Target]:
    actions, ends = list(NextAction), list(PossessionEnd)

    def index(value: object, options: Sequence[object]) -> int | None:
        return None if value is None else options.index(value)

    return [
        Target(
            "next_action",
            tuple(a.value for a in actions),
            {k: index(o.next_action, actions) for k, o in outcomes.items()},
        ),
        Target(
            "possession_end",
            tuple(e.value for e in ends),
            {k: index(o.possession_end, ends) for k, o in outcomes.items()},
        ),
        Target(
            "final_third",
            ("no", "yes"),
            {k: index(o.reaches_final_third, [False, True]) for k, o in outcomes.items()},
        ),
    ]


def distances(teams: dict[Key, str]) -> dict[str, DistanceFunction]:
    """The evaluated distances. Feature caching is on: every situation key is unique here."""

    return {
        "ball": BallDTWDistance(),
        "multi_agent": MultiAgentDistance(teams, cache=True),
        "interaction": InteractionAwareDistance(teams, cache=True),
        "interaction_no_pressure": InteractionAwareDistance(
            teams, interaction_weights=InteractionWeights(pressure=0.0), cache=True
        ),
        "interaction_no_support": InteractionAwareDistance(
            teams, interaction_weights=InteractionWeights(support=0.0), cache=True
        ),
        "interaction_no_closing_speed": InteractionAwareDistance(
            teams, interaction_weights=InteractionWeights(closing_speed=0.0), cache=True
        ),
    }


# --- scoring -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    forecasts: Forecasts
    brier: np.ndarray
    log_loss: np.ndarray


def score(forecasts: Forecasts) -> Scored:
    return Scored(
        forecasts,
        brier_scores(forecasts.probs, forecasts.y),
        log_losses(forecasts.probs, forecasts.y),
    )


def forecast_all(
    target: Target,
    rankings: dict[str, Rankings],
    keys: Sequence[Key],
    k: int,
    prior_strength: float,
) -> dict[str, Scored]:
    scored = {BASE: score(base_rate_forecasts(target, keys))}
    for method, ranked in rankings.items():
        scored[method] = score(precedent_forecasts(target, ranked, k, prior_strength))
        if scored[method].forecasts.keys != scored[BASE].forecasts.keys:
            raise RuntimeError(f"{method}: forecasts cover different situations than the base rate")
    return scored


def comparisons(scored: dict[str, Scored]) -> list[tuple[str, str, str, BootstrapInterval]]:
    """(metric, method, baseline, interval) for every planned comparison."""

    planned = [(m, BASE) for m in scored if m != BASE]
    planned += [(m, "ball") for m in scored if m not in (BASE, "ball") and "ball" in scored]
    planned += [(m, base) for m, base in ABLATIONS.items() if m in scored and base in scored]
    out = []
    for method, baseline in planned:
        for metric in ("brier", "log_loss"):
            a, b = getattr(scored[method], metric), getattr(scored[baseline], metric)
            out.append((metric, method, baseline, paired_bootstrap(a, b)))
    return out


# --- output ------------------------------------------------------------------------------


def print_table(target: Target, by_k: dict[int, dict[str, Scored]], primary_k: int) -> None:
    primary = by_k[primary_k]
    n = len(primary[BASE].forecasts.keys)
    counts = Counter(target.classes[i] for i in primary[BASE].forecasts.y)
    print(f"\n== {target.name}  (n = {n}; {dict(counts)})")
    header = f"  {'method':<30}{'Brier':>8}{'log-loss':>10}   Brier by k " + " ".join(
        f"{k:>6}" for k in by_k
    )
    print(header)
    for method in primary:
        row = primary[method]
        by_k_brier = " ".join(f"{by_k[k][method].brier.mean():>6.3f}" for k in by_k)
        print(
            f"  {method:<30}{row.brier.mean():>8.3f}{row.log_loss.mean():>10.3f}   "
            f"{'':<10} {by_k_brier}"
        )


def write_csvs(
    output_dir: Path,
    results: dict[str, dict[int, dict[str, Scored]]],
    compared: dict[str, list[tuple[str, str, str, BootstrapInterval]]],
) -> None:
    with (output_dir / "scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "method", "k", "n", "brier", "log_loss"])
        for target, by_k in results.items():
            for k, scored in by_k.items():
                for method, s in scored.items():
                    k_value = "" if method == BASE else k
                    writer.writerow(
                        [target, method, k_value, len(s.brier), s.brier.mean(), s.log_loss.mean()]
                    )
    with (output_dir / "comparisons.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["target", "metric", "method", "baseline", "mean_diff", "ci_low", "ci_high"]
        )
        for target, rows in compared.items():
            for metric, method, baseline, ci in rows:
                writer.writerow([target, metric, method, baseline, ci.mean, ci.low, ci.high])


def calibration_figure(scored: dict[str, Scored], target: Target, k: int) -> Figure:
    """Small multiples: one reliability diagram per method, for the target's last class."""

    cls = len(target.classes) - 1
    methods = list(scored)
    n_cols = min(4, len(methods))
    n_rows = -(-len(methods) // n_cols)
    fig = Figure(figsize=(3.0 * n_cols, 3.1 * n_rows), layout="constrained")
    grid = np.atleast_2d(fig.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False))
    for index, ax in enumerate(grid.flat):
        if index >= len(methods):
            ax.set_visible(False)
            continue
        method = methods[index]
        f = scored[method].forecasts
        bins = calibration_bins(f.probs, f.y, cls, n_bins=10)
        filled = bins.count > 0
        x, y = bins.mean_predicted[filled], bins.observed_rate[filled]
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.5, zorder=1)
        ax.plot(x, y, color=CURVE, linewidth=2, zorder=2)
        # Dot area is proportional to the number of forecasts in the bin, so bins holding
        # one or two forecasts (and their noisy observed rates) read as small.
        ax.scatter(
            x,
            y,
            s=6 + 300 * bins.count[filled] / len(f.y),
            color=CURVE,
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        ax.set_title(method.replace("_", " "), color=INK, fontsize=9, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(colors=MUTED, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    for ax in grid[-1]:
        ax.set_xlabel("forecast P(yes)", color=MUTED, fontsize=8)
    for ax in grid[:, 0]:
        ax.set_ylabel("observed frequency", color=MUTED, fontsize=8)
    fig.suptitle(
        f"Calibration, {target.name.replace('_', ' ')} (k = {k}). Diagonal = perfectly "
        "calibrated; dot size = number of forecasts in the bin",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    return fig


# --- main --------------------------------------------------------------------------------


def progress_printer(method: str) -> Callable[[int, int], None]:
    start = time.perf_counter()

    def report(done: int, total: int) -> None:
        if done == total or done % 50 == 0:
            print(f"  {method:<30} {done:>4}/{total}  ({time.perf_counter() - start:.0f}s)")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--games-dir", type=Path, default=GAMES_DIR, help="Metrica data dir")
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=["metrica"], help="corpus to evaluate"
    )
    parser.add_argument("--workers", type=int, default=1, help="processes for ranking")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--k", type=int, default=PRIMARY_K, help="primary k (fixed in advance)")
    parser.add_argument("--prior-strength", type=float, default=DEFAULT_PRIOR_STRENGTH)
    args = parser.parse_args(argv)
    k_grid = tuple(sorted({*K_GRID, args.k}))

    print(f"Loading {', '.join(args.datasets)}:")
    corpus = corpus_from(load_matches(args.datasets, args.games_dir), progress=True)
    situations = [w.situation for w in corpus.windows]
    n_matches = len({s.match_id for s in situations})
    print(f"Situations evaluated: {len(situations)} from {n_matches} matches")
    for reason, count in corpus.excluded.most_common():
        print(f"  excluded  {count:>4}  {reason}")

    all_distances = distances(corpus.teams)
    rankings: dict[str, Rankings] = {}
    print("\nRanking precedents (other matches only):")
    for method in args.methods:
        rankings[method] = cross_match_rankings(
            situations,
            all_distances[method],
            BruteForceRetriever(),
            RANKED_NEIGHBOURS,
            progress=progress_printer(method),
            workers=args.workers,
        )

    keys = [key_of(s) for s in situations]
    results: dict[str, dict[int, dict[str, Scored]]] = {}
    compared: dict[str, list[tuple[str, str, str, BootstrapInterval]]] = {}
    for target in targets(corpus.outcomes):
        results[target.name] = {
            k: forecast_all(target, rankings, keys, k, args.prior_strength) for k in k_grid
        }
        compared[target.name] = comparisons(results[target.name][args.k])
        print_table(target, results[target.name], args.k)
        for metric, method, baseline, ci in compared[target.name]:
            if metric == "brier":
                verdict = (
                    "better" if ci.high < 0 else "worse" if ci.low > 0 else "no clear difference"
                )
                print(
                    f"     {method:<30} vs {baseline:<12} Brier diff {ci.mean:+.4f} "
                    f"[{ci.low:+.4f}, {ci.high:+.4f}]  {verdict}"
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csvs(args.output_dir, results, compared)
    final_third = next(t for t in targets(corpus.outcomes) if t.name == "final_third")
    calibration_figure(results["final_third"][args.k], final_third, args.k).savefig(
        args.output_dir / "calibration.png", dpi=130
    )
    print(f"\nSaved scores.csv, comparisons.csv and calibration.png to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
