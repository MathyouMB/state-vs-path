"""State versus path: does a precedent's predictive value come from where everyone is now, or
from how they got there? (``docs/methods/state_versus_path.md``)

The grid crosses the three trajectory distances with four ways of comparing frames. Each
distance keeps its own features, scales, weights and mirror invariance; only which frames are
compared, and whether DTW aligns them, changes:

    dtw_full           every frame, banded DTW (the distances' own setting)
    aligned_full       every frame, frame t against frame t
    aligned_last_1s    the last 1 s, frame t against frame t
    last_frame         the last frame only

Every comparison runs the distances' own DTW kernel, with a band of 0 frames when aligned, so
a distance is always the summed frame cost divided by the number of frames compared: the mean
frame cost, whatever the number of frames. ``end_state`` is scored beside the grid as a
reference, and ``aligned_last_0.2s`` for the sanity check of the plateau between the last 1 s
and the last 0.2 s. Every method ranks the same situations against the same candidates, under
the evaluation's protocol (``protocol``, D6).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import (
    DEFAULT_WINDOW_FRAMES,
    BallDTWDistance,
    DistanceFunction,
    EndStateDistance,
    InteractionAwareDistance,
    MultiAgentDistance,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, Retriever
from situation_corpus import DEFAULT_PRIOR_STRENGTH, PRIMARY_K, EvaluationCorpus, targets
from soccer_situation_domain import FRAME_SECONDS, Situation, SituationKey, situation_key

from .methods import END_STATE
from .protocol import Forecasts, Rankings, cross_match_rankings
from .report import BASE, Scored, forecast_all
from .run import MAX_NEIGHBOURS

Similarity = Literal["ball", "multi_agent", "interaction"]
Temporal = Literal["dtw_full", "aligned_full", "aligned_last_1s", "aligned_last_0.2s", "last_frame"]

SIMILARITIES: tuple[Similarity, ...] = ("ball", "multi_agent", "interaction")
GRID_TEMPORALS: tuple[Temporal, ...] = ("dtw_full", "aligned_full", "aligned_last_1s", "last_frame")
SANITY_TEMPORAL: Temporal = "aligned_last_0.2s"
REFERENCE_METHOD = END_STATE
TrajectoryDistance = BallDTWDistance | MultiAgentDistance | InteractionAwareDistance


@dataclass(frozen=True)
class FrameComparison:
    """Which of a situation's frames a distance compares, and the DTW band between them."""

    band_frames: int
    last_frames: int | None  # None: every frame

    def compared_frames(self, situation_frames: int) -> range:
        """The 0-based indices of the frames compared in a situation of ``situation_frames``."""

        if self.last_frames is None:
            return range(situation_frames)

        return range(situation_frames - self.last_frames, situation_frames)


TEMPORALS: dict[Temporal, FrameComparison] = {
    "dtw_full": FrameComparison(DEFAULT_WINDOW_FRAMES, None),
    "aligned_full": FrameComparison(0, None),
    "aligned_last_1s": FrameComparison(0, round(1.0 / FRAME_SECONDS)),
    "aligned_last_0.2s": FrameComparison(0, round(0.2 / FRAME_SECONDS)),
    "last_frame": FrameComparison(0, 1),
}


def cell_name(similarity: Similarity, temporal: Temporal) -> str:
    return f"{similarity}/{temporal}"


CELLS: dict[str, tuple[Similarity, Temporal]] = {
    cell_name(similarity, temporal): (similarity, temporal)
    for temporal in (*GRID_TEMPORALS, SANITY_TEMPORAL)
    for similarity in SIMILARITIES
}
GRID = tuple(
    cell_name(similarity, temporal) for similarity in SIMILARITIES for temporal in GRID_TEMPORALS
)
SANITY = tuple(cell_name(similarity, SANITY_TEMPORAL) for similarity in SIMILARITIES)
ALL_METHODS = (*GRID, END_STATE, *SANITY)


def cell_distance(
    similarity: Similarity, temporal: Temporal, teams: Mapping[SituationKey, str]
) -> TrajectoryDistance:
    """The ``similarity`` distance, comparing frames as ``temporal`` says."""

    comparison = TEMPORALS[temporal]
    band, last_frames = comparison.band_frames, comparison.last_frames
    if similarity == "ball":
        return BallDTWDistance(window=band, last_frames=last_frames)
    if similarity == "multi_agent":
        return MultiAgentDistance(teams, window=band, last_frames=last_frames, cache=True)

    return InteractionAwareDistance(teams, window=band, last_frames=last_frames, cache=True)


def method_distance(name: str, teams: Mapping[SituationKey, str]) -> DistanceFunction:
    """A grid cell's distance by its ``cell_name``, or ``end_state`` with its own settings."""

    if name == END_STATE:
        return EndStateDistance(teams, cache=True)
    if name not in CELLS:
        raise ValueError(f"unknown method {name!r}; choose from {list(ALL_METHODS)}")

    return cell_distance(*CELLS[name], teams)


@dataclass(frozen=True)
class GridResult:
    """Every method's rankings and, by target, the base rate's and every method's scores."""

    k: int
    rankings: dict[str, Rankings]
    scored: dict[str, dict[str, Scored]]  # target -> method -> scores, base rate first
    seconds: dict[str, float]

    @property
    def methods(self) -> list[str]:
        return list(self.rankings)

    def brier(self, target: str, method: str) -> float:
        """The mean Brier score of ``method`` (or ``BASE``) on ``target``."""

        return float(self.scored[target][method].brier.mean())

    def gain(self, target: str, method: str) -> float:
        """The base rate's mean Brier score minus the method's: positive is better."""

        return self.brier(target, BASE) - self.brier(target, method)

    def mean_gain(self, method: str) -> float:
        """The Brier gain averaged over the targets, each target weighted equally."""

        return float(np.mean([self.gain(target, method) for target in self.scored]))


def run_grid(
    corpus: EvaluationCorpus,
    methods: Sequence[str] = ALL_METHODS,
    k: int = PRIMARY_K,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    max_neighbours: int = MAX_NEIGHBOURS,
    workers: int = 1,
    retriever: Retriever | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> GridResult:
    """Rank every situation of ``corpus`` against the other matches' with each method, then
    forecast and score every target at ``k``, leave one match out (D6)."""

    situations = list(corpus.situations)
    rankings: dict[str, Rankings] = {}
    seconds: dict[str, float] = {}
    for name in methods:

        def progress(done: int, total: int, name: str = name) -> None:
            if on_progress is not None:
                on_progress(name, done, total)

        distance = method_distance(name, corpus.teams)
        searcher = BruteForceRetriever() if retriever is None else retriever

        start = time.perf_counter()
        rankings[name] = cross_match_rankings(
            situations, distance, searcher, max_neighbours, progress=progress, workers=workers
        )
        seconds[name] = time.perf_counter() - start

    keys = [situation_key(situation) for situation in situations]
    scored = {
        target.name: forecast_all(target, rankings, keys, k, prior_strength)
        for target in targets(corpus.outcomes)
    }
    return GridResult(k, rankings, scored, seconds)


@dataclass(frozen=True)
class NeighbourAgreement:
    """How alike two methods' top-k neighbours are, over the queries both ranked."""

    queries: int
    identical_sets: float  # share of queries with the same k neighbours, in any order
    identical_order: float  # share of queries with the same k neighbours in the same order
    mean_overlap: float  # mean share of the k neighbours the two have in common


def neighbour_agreement(a: Rankings, b: Rankings, k: int) -> NeighbourAgreement:
    if a.keys() != b.keys():
        raise ValueError("the two rankings must cover the same queries")

    same_set, same_order, overlap = [], [], []
    for query, ranked in a.items():
        first, second = ranked[:k], b[query][:k]
        same_set.append(set(first) == set(second))
        same_order.append(first == second)
        overlap.append(len(set(first) & set(second)) / k)

    return NeighbourAgreement(
        len(a), float(np.mean(same_set)), float(np.mean(same_order)), float(np.mean(overlap))
    )


@dataclass(frozen=True)
class ForecastAgreement:
    """How alike two methods' forecasts of the same queries are."""

    forecasts: int
    identical: float  # share of forecasts equal in every class
    mean_abs_difference: float  # over forecasts and classes
    max_abs_difference: float


def forecast_agreement(a: Forecasts, b: Forecasts) -> ForecastAgreement:
    if a.keys != b.keys:
        raise ValueError("the two forecasts must be of the same queries, in the same order")

    difference = np.abs(a.probs - b.probs)
    return ForecastAgreement(
        len(a.keys),
        float(np.mean((difference == 0).all(axis=1))),
        float(difference.mean()),
        float(difference.max()),
    )


@dataclass(frozen=True)
class DistanceAgreement:
    """How alike two distances are over the same pairs of situations."""

    pairs: int
    identical: float  # share of pairs given exactly the same distance
    mean_abs_difference: float
    rank_correlation: float  # Spearman's, over the pairs


def distance_agreement(
    a: DistanceFunction, b: DistanceFunction, pairs: Sequence[tuple[Situation, Situation]]
) -> DistanceAgreement:
    first = np.array([a(query, candidate) for query, candidate in pairs])
    second = np.array([b(query, candidate) for query, candidate in pairs])
    return DistanceAgreement(
        len(pairs),
        float(np.mean(first == second)),
        float(np.mean(np.abs(first - second))),
        float(np.corrcoef(ranks(first), ranks(second))[0, 1]),
    )


def ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each value's rank, 0 for the smallest, ties given their mean rank."""

    order = np.argsort(values, kind="stable")
    ranked = np.empty(len(values))
    ranked[order] = np.arange(len(values), dtype=np.float64)
    for value in np.unique(values):
        tied = values == value
        ranked[tied] = ranked[tied].mean()

    return ranked


def cross_match_pairs(
    situations: Sequence[Situation], count: int, seed: int = 0
) -> list[tuple[Situation, Situation]]:
    """``count`` random (query, candidate) pairs from different matches, drawn with a generator
    seeded with ``seed``."""

    generator = np.random.default_rng(seed)
    pairs: list[tuple[Situation, Situation]] = []
    while len(pairs) < count:
        query, candidate = generator.integers(0, len(situations), size=2)
        if situations[query].match_id != situations[candidate].match_id:
            pairs.append((situations[query], situations[candidate]))

    return pairs


@dataclass(frozen=True)
class FramesRead:
    """The frames a grid cell compares, as its settings say and as its distance reads them."""

    method: str
    situation_frames: tuple[int, int]  # fewest and most frames in a situation
    compared_frames: tuple[int, int]  # first and last 0-based index compared, settings
    rows_read: tuple[int, int]  # fewest and most per-frame rows the distance compares
    rows_are_the_last: bool  # the rows equal the whole situation's rows at those indices


def frames_read(
    name: str, situations: Sequence[Situation], teams: Mapping[SituationKey, str]
) -> FramesRead:
    """Check, on ``situations``, which frames grid cell ``name`` compares."""

    similarity, temporal = CELLS[name]
    distance = cell_distance(similarity, temporal, teams)
    whole = cell_distance(similarity, "dtw_full", teams)

    lengths, rows, are_last = [], [], []
    for situation in situations:
        read, every_row = distance.frame_features(situation), whole.frame_features(situation)
        compared = TEMPORALS[temporal].compared_frames(len(every_row))
        lengths.append(len(situation.tracking.timestamps))
        rows.append(len(read))
        are_last.append(np.array_equal(read, every_row[compared], equal_nan=True))

    compared = TEMPORALS[temporal].compared_frames(max(lengths))
    return FramesRead(
        name,
        (min(lengths), max(lengths)),
        (compared[0], compared[-1]),
        (min(rows), max(rows)),
        all(are_last),
    )


@dataclass(frozen=True)
class MethodComparison:
    """Two methods' results side by side: their gains, neighbours, forecasts and distances."""

    first: str
    second: str
    mean_gains: tuple[float, float]
    neighbours: NeighbourAgreement
    forecasts: dict[str, ForecastAgreement]  # by target
    distances: DistanceAgreement


def compare_methods(
    result: GridResult,
    teams: Mapping[SituationKey, str],
    first: str,
    second: str,
    pairs: Sequence[tuple[Situation, Situation]],
) -> MethodComparison:
    return MethodComparison(
        first,
        second,
        (result.mean_gain(first), result.mean_gain(second)),
        neighbour_agreement(result.rankings[first], result.rankings[second], result.k),
        {
            target: forecast_agreement(scored[first].forecasts, scored[second].forecasts)
            for target, scored in result.scored.items()
        },
        distance_agreement(method_distance(first, teams), method_distance(second, teams), pairs),
    )


def sanity_pairs() -> list[tuple[str, str]]:
    """The pairs of methods the sanity check compares, for each similarity: the last 1 s and
    the last 0.2 s first, then each step towards the last frame, and DTW against none."""

    steps: tuple[tuple[Temporal, Temporal], ...] = (
        ("aligned_last_1s", "aligned_last_0.2s"),
        ("aligned_last_0.2s", "last_frame"),
        ("aligned_last_1s", "last_frame"),
        ("dtw_full", "aligned_full"),
    )
    return [
        (cell_name(similarity, first), cell_name(similarity, second))
        for similarity in SIMILARITIES
        for first, second in steps
    ]


def gain_table(result: GridResult, target: str | None) -> str:
    """A markdown table of the grid's Brier gains on ``target`` (None: the mean over the
    targets), one row per similarity and one column per temporal setting, the best in bold."""

    def gain(method: str) -> float:
        return result.mean_gain(method) if target is None else result.gain(target, method)

    best = max((cell for cell in GRID if cell in result.rankings), key=gain)
    header = ["Similarity measure", *(TEMPORAL_TITLES[temporal] for temporal in GRID_TEMPORALS)]
    rows = [header, ["---"] * len(header)]
    for similarity in SIMILARITIES:
        row = [SIMILARITY_TITLES[similarity]]
        for temporal in GRID_TEMPORALS:
            cell = cell_name(similarity, temporal)
            text = "not run" if cell not in result.rankings else f"{gain(cell):+.5f}"
            row.append(f"**{text}**" if cell == best else text)

        rows.append(row)

    rows.append(["Global base rate", *(["0"] * len(GRID_TEMPORALS))])

    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


SIMILARITY_TITLES: dict[Similarity, str] = {
    "ball": "Ball-only",
    "multi_agent": "Multi-agent",
    "interaction": "Interaction-aware",
}
TEMPORAL_TITLES: dict[Temporal, str] = {
    "dtw_full": "Full 5s with DTW",
    "aligned_full": "Full 5s without DTW",
    "aligned_last_1s": "Last 1s",
    "aligned_last_0.2s": "Last 0.2s",
    "last_frame": "Last frame only",
}
