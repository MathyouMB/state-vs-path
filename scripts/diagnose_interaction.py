#!/usr/bin/env python3
"""Diagnostics: what drives InteractionAwareDistance, original vs revised config; saves a PNG.

Same deterministic query and Game 2 corpus as compare_retrieval.py. Compares:

  original  pitch-scale normalisation (125 m, 20 m/s), carrier_status weight 1.0
  revised   local scales (10 m, 20 m, 10 m/s), carrier_status weight 0.0 (the default)

and reports, along each score's actual DTW path:
  1. interaction feature time series for the query and its revised top 3;
  2. per-feature and per-group contributions to the score;
  3. the ball / team-shape / interaction split;
  4. top 3 and ranks under both configs and with interaction groups off (which
     equals MultiAgentDistance);
  5. with --all-queries: over every Game 1 query, how often the interaction
     features change the top 3 relative to the shape-only ranking.

Exploratory calibration only. Nothing is tuned and no predictive claim is made.

Usage:
    uv run python -B scripts/diagnose_interaction.py [--all-queries]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))

import demo_retrieval as demo
from distance_similarity_functions.interaction import (
    INTERACTION_FEATURE_NAMES,
    InteractionAwareDistance,
    InteractionWeights,
    original_configuration,
)
from distance_similarity_functions.interaction_diagnostics import GROUPS, explain
from distance_similarity_functions.multi_agent import _dtw

DEFAULT_OUTPUT = demo.ROOT / "outputs" / "interaction_diagnostics.png"
QUERY_INK = "#262624"
MUTED = "#6b6a65"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # validated categorical slots 1-3
PARTS = {  # validated categorical slots 1-5, fixed order
    "ball": "#2a78d6",
    "team shape": "#eb6834",
    "pressure": "#1baf7a",
    "support": "#eda100",
    "closing speed": "#e87ba4",
}
FEATURE_TITLES = {
    "pressure": "Defensive pressure: carrier to nearest opponent (m)",
    "support_nearest": "Support: carrier to nearest teammate (m)",
    "support_mean3": "Support: mean distance to 3 nearest teammates (m)",
    "closing_speed": "Nearest opponent closing speed (m/s, + = approaching)",
}
SHAPE_ONLY = InteractionWeights(0.0, 0.0, 0.0, 0.0)


def short(sid: str) -> str:
    return sid.removeprefix("Sample_Game_").replace("-prefix5s", "")


def configs(teams) -> dict[str, InteractionAwareDistance]:
    return {
        "original": original_configuration(teams),
        "revised": InteractionAwareDistance(teams),
        "shape only": InteractionAwareDistance(teams, interaction_weights=SHAPE_ONLY),
    }


class Ranker:
    """Full corpus ranking with each situation's representation computed once.

    Uses the distance's own representation / frame_costs / DTW, so every score
    equals fn(query, candidate).
    """

    def __init__(self, fn: InteractionAwareDistance, windows) -> None:
        self.fn = fn
        self.reps = {w.situation.id: fn.representation(w.situation) for w in windows}

    def ranking(self, query_id: str, corpus_ids: list[str]) -> list[tuple[float, str]]:
        q = self.reps[query_id]
        scored = [
            (_dtw(self.fn.frame_costs(q, self.reps[c]), self.fn.window), c) for c in corpus_ids
        ]
        return sorted(scored)


def compare_top3(top: list[str], base: list[str]) -> str:
    """'identical' (same order), 'reordered' (same set) or 'different_set'."""

    if top == base:
        return "identical"
    return "reordered" if set(top) == set(base) else "different_set"


def summarise_top3(pairs: list[tuple[list[str], list[str]]]) -> dict[str, float]:
    """Counts of each compare_top3 outcome over (top, base) pairs, plus mean set overlap."""

    kinds = [compare_top3(top, base) for top, base in pairs]
    counts = {k: kinds.count(k) for k in ("identical", "reordered", "different_set")}
    return {
        "queries": len(pairs),
        **counts,
        "any_change": counts["reordered"] + counts["different_set"],
        "same_set": counts["identical"] + counts["reordered"],
        "mean_overlap": float(np.mean([len(set(t) & set(b)) for t, b in pairs])),
    }


def parts(ex) -> dict[str, float]:
    return {
        "ball": ex.groups["ball"],
        "team shape": ex.categories["team shape"],
        "pressure": ex.features["pressure"],
        "support": ex.features["support_nearest"] + ex.features["support_mean3"],
        "closing speed": ex.features["closing_speed"],
    }


def run(
    games_dir: Path = demo.GAMES_DIR,
    output: Path = DEFAULT_OUTPUT,
    query_id: str | None = None,
    all_queries: bool = False,
) -> dict:
    matches = demo.load(games_dir)
    windows = demo.orient(matches, demo.extract(demo.segment(matches)))
    query, corpus = demo.select(windows, query_id)
    queries = windows[demo.QUERY_GAME] if all_queries else [query]
    teams = {
        (w.situation.match_id, w.situation.id): w.segment.possession.team_id
        for w in [*queries, query, *corpus]
    }
    by_id = {w.situation.id: w for w in corpus}
    corpus_ids = [w.situation.id for w in corpus]
    fns = configs(teams)
    rankers = {name: Ranker(fn, [*queries, query, *corpus]) for name, fn in fns.items()}

    rankings = {name: r.ranking(query.situation.id, corpus_ids) for name, r in rankers.items()}
    tops = {name: [sid for _, sid in ranked[:3]] for name, ranked in rankings.items()}
    ranks = {
        name: {sid: k for k, (_, sid) in enumerate(ranked, 1)} for name, ranked in rankings.items()
    }
    candidates = list(dict.fromkeys([*tops["revised"], *tops["original"], *tops["shape only"]]))
    explanations = {
        name: {s: explain(fns[name], query.situation, by_id[s].situation) for s in candidates}
        for name in ("original", "revised")
    }

    aggregate = None
    if all_queries:
        aggregate = {}
        for name in ("original", "revised"):
            pairs = [
                (
                    [s for _, s in rankers[name].ranking(q.situation.id, corpus_ids)[:3]],
                    [s for _, s in rankers["shape only"].ranking(q.situation.id, corpus_ids)[:3]],
                )
                for q in queries
            ]
            aggregate[name] = summarise_top3(pairs)

    figure(
        query,
        [by_id[s] for s in tops["revised"]],
        fns["revised"],
        candidates,
        explanations["revised"],
        ranks["revised"],
        output,
    )
    return {
        "query": query.situation.id,
        "corpus_size": len(corpus),
        "tops": tops,
        "ranks": ranks,
        "explanations": explanations,
        "aggregate": aggregate,
        "output": output,
    }


# --- figure ------------------------------------------------------------------------------------


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#ecebe6", linewidth=0.8)
    ax.set_axisbelow(True)


def figure(query, neighbours, fn, candidates, explanations, ranks, output: Path) -> None:
    fig = Figure(figsize=(17, 10.5), layout="constrained")
    axes = fig.subplots(2, 3)
    series = [(f"Query {short(query.situation.id)}", query, QUERY_INK, 2.4)] + [
        (f"#{i} {short(w.situation.id)}", w, SERIES[i - 1], 1.6)
        for i, w in enumerate(neighbours, 1)
    ]
    features = {label: fn.features(w.situation) for label, w, _, _ in series}

    for ax, name in zip(axes.ravel()[:4], INTERACTION_FEATURE_NAMES, strict=False):
        col = INTERACTION_FEATURE_NAMES.index(name)
        for label, w, colour, width in series:
            t = w.situation.tracking.timestamps - w.situation.tracking.timestamps[0]
            ax.plot(t, features[label].values[:, col], color=colour, linewidth=width, label=label)
        if name == "closing_speed":
            ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(FEATURE_TITLES[name], fontsize=10, loc="left")
        ax.set_xlabel(
            "seconds into situation (gaps = no confident carrier)", fontsize=8, color=MUTED
        )
        _style(ax)

    ax = axes[1, 1]  # carrier availability raster
    for row, (label, w, colour, _) in enumerate(series):
        t = w.situation.tracking.timestamps - w.situation.tracking.timestamps[0]
        assigned = features[label].assigned
        dt = float(np.median(np.diff(t)))
        ax.broken_barh(
            [(t[k], dt) for k in np.flatnonzero(assigned)],
            (row - 0.35, 0.7),
            color=colour,
            linewidth=0,
        )
        ax.text(t[-1] + 0.1, row, f"{assigned.mean():.0%}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(series)), [s[0] for s in series], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 5.6)
    ax.set_title("Ball carrier assigned (within 2 m): validity mask", fontsize=10, loc="left")
    ax.set_xlabel("seconds into situation", fontsize=8, color=MUTED)
    _style(ax)
    ax.grid(False)

    ax = axes[1, 2]  # score split, revised config
    labels = [f"{short(s)}  (rank {ranks[s]})" for s in candidates]
    left = np.zeros(len(candidates))
    for part, colour in PARTS.items():
        values = np.array([parts(explanations[s])[part] for s in candidates])
        ax.barh(
            labels,
            values,
            left=left,
            color=colour,
            edgecolor="white",
            linewidth=2,
            label=part,
            height=0.6,
        )
        left += values
    for y, total in enumerate(left):
        ax.text(total + 0.004, y, f"{total:.3f}", va="center", fontsize=8, color=QUERY_INK)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.15)
    ax.set_title("Revised score split along the DTW path", fontsize=10, loc="left", pad=22)
    ax.legend(
        fontsize=8,
        frameon=False,
        ncols=5,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        handlelength=1,
        columnspacing=0.8,
    )
    ax.set_xlabel("contribution to score", fontsize=8, color=MUTED)
    ax.tick_params(axis="y", labelsize=8)
    _style(ax)
    ax.grid(axis="x", color="#ecebe6", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    handles = [Line2D([], [], color=c, linewidth=w, label=lbl) for lbl, _, c, w in series]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle(
        f"Interaction features (revised config): query {short(query.situation.id)} vs its top 3",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)


# --- report ------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="PNG path")
    parser.add_argument("--games-dir", type=Path, default=demo.GAMES_DIR, help="Metrica data dir")
    parser.add_argument("--query-id", help=f"{demo.QUERY_GAME} situation id to query")
    parser.add_argument(
        "--all-queries", action="store_true", help="also summarise every Game 1 query (slower)"
    )
    args = parser.parse_args(argv)
    r = run(args.games_dir, args.output, args.query_id, args.all_queries)

    print(f"Query:  {r['query']}")
    print(f"Corpus: {r['corpus_size']} {demo.CORPUS_GAME} situations\n")
    for name, ids in r["tops"].items():
        print(f"top 3  {name:<11} " + "  ".join(short(s) for s in ids))

    groups = [g for g in GROUPS if g != "carrier_status"] + ["carrier_status"]
    for name in ("original", "revised"):
        print(f"\nContributions, {name} config (along each score's DTW path)")
        head = f"{'candidate':<12}{'rank':>5}" + "".join(f"{g[:8]:>9}" for g in groups)
        print(head + f"{'score':>8}")
        for sid, ex in r["explanations"][name].items():
            cells = "".join(f"{ex.groups[g]:>9.4f}" for g in groups)
            print(f"{short(sid):<12}{r['ranks'][name][sid]:>5}{cells}{ex.score:>8.4f}")

    print("\nIndividual interaction features, revised config")
    print(
        f"{'candidate':<12}"
        + "".join(f"{f:>17}" for f in INTERACTION_FEATURE_NAMES)
        + f"{'share of score':>16}"
    )
    for sid, ex in r["explanations"]["revised"].items():
        cells = "".join(f"{ex.features[f]:>17.4f}" for f in INTERACTION_FEATURE_NAMES)
        share = sum(ex.features.values()) / ex.score
        print(f"{short(sid):<12}{cells}{share:>16.0%}")

    print("\nScore split, revised: ball / team shape / interaction")
    for sid, ex in r["explanations"]["revised"].items():
        c = ex.categories
        print(
            f"  {short(sid):<12} "
            + "  ".join(f"{k} {v:.3f} ({v / ex.score:.0%})" for k, v in c.items())
        )

    print("\nRanks: original -> revised (shape only)")
    for sid in r["explanations"]["revised"]:
        rk = r["ranks"]
        print(
            f"  {short(sid):<12} {rk['original'][sid]:>3} -> {rk['revised'][sid]:>3}"
            f"   ({rk['shape only'][sid]:>3})"
        )

    if r["aggregate"]:
        print("\nAll queries: top 3 vs shape-only top 3 (interaction groups off)")
        print(
            f"  {'config':<9}{'identical':>11}{'reordered':>11}{'different set':>15}"
            f"{'any change':>12}{'mean overlap':>14}"
        )
        for name, a in r["aggregate"].items():
            print(
                f"  {name:<9}{a['identical']:>11}{a['reordered']:>11}{a['different_set']:>15}"
                f"{a['any_change']:>12}{a['mean_overlap']:>11.2f}/3   (of {a['queries']})"
            )
        print("  identical = same three in the same order; reordered = same three, other order;")
        print(
            "  different set = at least one neighbour replaced; any change = reordered + different set"
        )
    print(f"\nSaved:  {r['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
