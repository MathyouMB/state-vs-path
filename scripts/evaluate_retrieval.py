#!/usr/bin/env python3
"""Predictive-validity pilot: do retrieved precedents forecast what happens next?

For every 5 s situation, retrieve its k nearest situations from the *other* matches
with each distance function, turn their outcomes into a forecast, and score it with
Brier score and log-loss against what actually happened (docs/decisions.md, D6).
Methods are compared against the global base rate and against ball-only retrieval;
the interaction-aware distance is also ablated one interaction group at a time. The
learned-embedding baseline (play2vec) is refitted for each held-out match on the other
matches only, so the held-out match never informs it.

Outputs (in --output-dir, default outputs/evaluation/):
    scores.csv        mean Brier / log-loss per target, method and k
    comparisons.csv   paired-bootstrap 95% intervals at the primary k
    calibration.png   reliability diagrams for the final-third target

k: the primary k is fixed in advance (PRIMARY_K); the other values in K_GRID are a
sensitivity check, not a search, so no k is chosen by looking at test scores.

Data: --datasets picks the corpus (default: Metrica only). For example,
``--datasets metrica idsse pff soccertrack`` evaluates every loadable match of the four
datasets. Per D8, results that include SoccerTrack are also reported without it.
Ranking is the slow step; --workers spreads it over processes (identical results).

Usage:
    uv run python -B scripts/evaluate_retrieval.py
    uv run python -B scripts/evaluate_retrieval.py --methods ball multi_agent
    uv run python -B scripts/evaluate_retrieval.py --datasets metrica idsse pff --workers 14
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from dataset_loaders import idsse, pff, soccertrack
from dataset_loaders.metrica import load_match
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.interaction import (
    InteractionAwareDistance,
    InteractionWeights,
)
from distance_similarity_functions.multi_agent import MultiAgentDistance
from distance_similarity_functions.play2vec import (
    Play2VecConfig,
    Play2VecFitter,
    precompute_features,
)
from evaluation.prediction import DEFAULT_PRIOR_STRENGTH
from evaluation.protocol import (
    Forecasts,
    Key,
    Rankings,
    Target,
    base_rate_forecasts,
    cross_match_rankings,
    key_of,
    per_fold_rankings,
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
from soccer_situation_domain.match import Match
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

ROOT = Path(__file__).resolve().parents[1]
GAMES_DIR = ROOT / "data" / "raw" / "metrica" / "data"
GAMES = ("Sample_Game_1", "Sample_Game_2")
IDSSE_DIR = ROOT / "data" / "raw" / "idsse"
PFF_DIR = ROOT / "data" / "raw" / "pff-world-cup-2022"
SOCCERTRACK_DIR = ROOT / "data" / "raw" / "soccertrack-v2"
DATASETS = ("metrica", "idsse", "pff", "soccertrack")
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "evaluation"
CORPUS_CACHE_DIR = ROOT / "outputs" / "evaluation_cache"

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
    "play2vec",
)
LEARNED = ("play2vec",)  # fitted per held-out match, on the other matches only
ABLATIONS = {m: "interaction" for m in METHODS if m.startswith("interaction_no_")}

INK, MUTED, GRID, CURVE = "#262624", "#6b6a65", "#e4e2dc", "#2a78d6"


# --- data --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Corpus:
    windows: tuple[SituationWindow, ...]
    outcomes: dict[Key, SituationOutcome]
    teams: dict[Key, str]
    excluded: Counter[str]


def load_matches(datasets: Sequence[str], games_dir: Path = GAMES_DIR) -> Iterator[Match]:
    """Every loadable match of the chosen datasets, one at a time."""

    for dataset in datasets:
        if dataset == "metrica":
            yield from (load_match(games_dir / game) for game in GAMES)
        elif dataset == "idsse":
            yield from (idsse.load_match(IDSSE_DIR, m) for m in idsse.list_matches(IDSSE_DIR))
        elif dataset == "pff":
            yield from (pff.load_match(PFF_DIR, m) for m in pff.list_matches(PFF_DIR))
        elif dataset == "soccertrack":
            yield from (
                soccertrack.load_match(SOCCERTRACK_DIR, m)
                for m in soccertrack.list_matches(SOCCERTRACK_DIR)
            )
        else:
            raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")


def build_corpus(games_dir: Path, games: Sequence[str]) -> Corpus:
    """The Metrica corpus: oriented, labelled situations with complete tracking."""

    return corpus_from(load_match(games_dir / game) for game in games)


def corpus_from(matches: Iterable[Match], progress: bool = False) -> Corpus:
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


@dataclass(frozen=True)
class Evaluated:
    """What the evaluation needs from a corpus: small enough to cache on disk."""

    situations: tuple[Situation, ...]
    outcomes: dict[Key, SituationOutcome]
    teams: dict[Key, str]
    excluded: Counter[str]


def evaluated(corpus: Corpus) -> Evaluated:
    kept = {key_of(w.situation) for w in corpus.windows}
    return Evaluated(
        situations=tuple(w.situation for w in corpus.windows),
        outcomes=corpus.outcomes,
        teams={k: v for k, v in corpus.teams.items() if k in kept},
        excluded=corpus.excluded,
    )


def _source_files(datasets: Sequence[str], games_dir: Path) -> list[Path]:
    roots = {
        "metrica": games_dir,
        "idsse": IDSSE_DIR,
        "pff": PFF_DIR,
        "soccertrack": SOCCERTRACK_DIR,
    }
    return sorted(p for d in datasets for p in roots[d].rglob("*") if p.is_file())


def corpus_cache_key(datasets: Sequence[str], games_dir: Path) -> str:
    """Changes whenever the chosen data or any project source file changes."""

    digest = hashlib.sha256(repr(sorted(datasets)).encode())
    for path in _source_files(datasets, games_dir):
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for path in sorted((ROOT / "src").rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _save_evaluated(result: Evaluated, path: Path) -> None:
    """Arrays to ``<path>.npz``, everything else to ``<path>.json``."""

    arrays: dict[str, NDArray[np.float64]] = {}
    for i, situation in enumerate(result.situations):
        seq = situation.tracking
        for name in ("timestamps", "ball", "home_players", "away_players"):
            arrays[f"{i}_{name}"] = getattr(seq, name)
    meta = {
        "situations": [[s.id, s.match_id, s.period] for s in result.situations],
        "outcomes": [
            [
                list(key),
                None if o.next_action is None else o.next_action.value,
                None if o.possession_end is None else o.possession_end.value,
                o.reaches_final_third,
            ]
            for key, o in result.outcomes.items()
        ],
        "teams": [[list(key), team] for key, team in result.teams.items()],
        "excluded": dict(result.excluded),
    }
    np.savez(path.with_suffix(".npz"), allow_pickle=False, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta))


def _read_evaluated(path: Path) -> Evaluated:
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as arrays:
        situations = tuple(
            Situation(
                id=sid,
                match_id=match,
                period=period,
                tracking=TrackingSequence(
                    timestamps=arrays[f"{i}_timestamps"],
                    ball=arrays[f"{i}_ball"],
                    home_players=arrays[f"{i}_home_players"],
                    away_players=arrays[f"{i}_away_players"],
                ),
            )
            for i, (sid, match, period) in enumerate(meta["situations"])
        )
    outcomes = {
        (key[0], key[1]): SituationOutcome(
            next_action=None if action is None else NextAction(action),
            possession_end=None if end is None else PossessionEnd(end),
            reaches_final_third=final_third,
        )
        for key, action, end, final_third in meta["outcomes"]
    }
    teams = {(key[0], key[1]): team for key, team in meta["teams"]}
    return Evaluated(situations, outcomes, teams, Counter(meta["excluded"]))


def load_evaluated(datasets: Sequence[str], games_dir: Path, cache_dir: Path | None) -> Evaluated:
    """The evaluated corpus, from the disk cache when the data and code are unchanged."""

    path = None
    if cache_dir is not None:
        stem = f"corpus-{'-'.join(datasets)}-{corpus_cache_key(datasets, games_dir)}"
        path = cache_dir / stem
        if path.with_suffix(".json").is_file() and path.with_suffix(".npz").is_file():
            print(f"Corpus from cache: {stem}")
            return _read_evaluated(path)
    print(f"Loading {', '.join(datasets)}:")
    result = evaluated(corpus_from(load_matches(datasets, games_dir), progress=True))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_evaluated(result, path)
        print(f"Cached the corpus as {path.name}")
    return result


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
    parser.add_argument(
        "--no-corpus-cache", action="store_true", help="always rebuild the corpus from raw data"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--k", type=int, default=PRIMARY_K, help="primary k (fixed in advance)")
    parser.add_argument("--prior-strength", type=float, default=DEFAULT_PRIOR_STRENGTH)
    args = parser.parse_args(argv)
    k_grid = tuple(sorted({*K_GRID, args.k}))

    corpus = load_evaluated(
        args.datasets, args.games_dir, None if args.no_corpus_cache else CORPUS_CACHE_DIR
    )
    situations = list(corpus.situations)
    n_matches = len({s.match_id for s in situations})
    print(f"Situations evaluated: {len(situations)} from {n_matches} matches")
    for reason, count in corpus.excluded.most_common():
        print(f"  excluded  {count:>4}  {reason}")

    all_distances = distances(corpus.teams)
    rankings: dict[str, Rankings] = {}
    print("\nRanking precedents (other matches only):")
    for method in args.methods:
        if method in LEARNED:
            config = Play2VecConfig()
            fitter = Play2VecFitter(
                corpus.teams, config, precompute_features(situations, corpus.teams, config)
            )
            rankings[method] = per_fold_rankings(
                situations,
                fitter,
                BruteForceRetriever(),
                RANKED_NEIGHBOURS,
                progress=progress_printer(method),
                workers=args.workers,
            )
            continue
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
