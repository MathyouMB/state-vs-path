"""The retrieval methods the evaluation compares, by name.

    ball                           ball-only DTW: StratAlign 1.0, the baseline
    multi_agent                    ball + team shape
    interaction                    multi-agent + pressure, support, closing speed
    interaction_no_pressure        the interaction distance with one group's weight 0
    interaction_no_support           (the ablations; each is compared against
    interaction_no_closing_speed      `interaction`)
    end_state                      ball, teams and carrier in the window's last 0.2 s
    play2vec                       learned-embedding baseline, refitted per held-out match
    end_state_per_fold             end_state, its scales fitted per held-out match
    end_state_dtw                    the same features after every frame, under DTW
    end_state_hybrid                 the two added, weighted on the training matches

A method either is a fixed distance, ranked with ``cross_match_rankings``, or is
learned from data and refitted for each held-out match on the other matches only
(``per_fold_rankings``). ``Method.rank`` hides the difference. The three last ones fit
their scales on the training matches of each fold (``end_state_folds``), so that they
compare temporal alignment with no leakage from the held-out match.

A fixed distance can be told to compare only a situation's last frames (``last_frames``).
By default the DTW distances compare all of it and ``end_state`` averages the last 0.2 s.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from distance_similarity_functions import (
    STATE_FRAMES,
    BallDTWDistance,
    DistanceFunction,
    EndStateDistance,
    InteractionAwareDistance,
    InteractionWeights,
    MultiAgentDistance,
    Play2VecConfig,
    Play2VecFitter,
    precompute_features,
    raw_state_sequences,
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, CascadeRetriever, Retriever
from situation_corpus import TARGET_NAMES, EvaluationCorpus, targets
from soccer_situation_domain import SituationKey

from .end_state_folds import EndStateFoldFitter, EndStateHybridFitter
from .protocol import Fit, OnFold, Rankings, cross_match_rankings, per_fold_rankings

BALL = "ball"
MULTI_AGENT = "multi_agent"
INTERACTION = "interaction"
END_STATE = "end_state"
END_STATE_PER_FOLD = "end_state_per_fold"
END_STATE_DTW = "end_state_dtw"
END_STATE_HYBRID = "end_state_hybrid"

Progress = Callable[[int, int], None]
# A distance for a corpus, from its possessing teams and how many of each situation's last
# frames to compare (None: the distance's default).
BuildDistance = Callable[[Mapping[SituationKey, str], int | None], DistanceFunction]


@dataclass(frozen=True)
class Method:
    """One method: how to build its distance (or its per-fold fit) for a corpus."""

    name: str
    distance: BuildDistance | None = None
    fit: Callable[[EvaluationCorpus], Fit] | None = None

    def __post_init__(self) -> None:
        if (self.distance is None) == (self.fit is None):
            raise ValueError(f"{self.name}: give exactly one of distance or fit")

    @property
    def learned(self) -> bool:
        return self.fit is not None

    def rank(
        self,
        corpus: EvaluationCorpus,
        max_neighbours: int,
        workers: int = 1,
        progress: Progress | None = None,
        retriever: Retriever | None = None,
        last_frames: int | None = None,
        on_fold: OnFold | None = None,
    ) -> Rankings:
        """Each situation's nearest situations from other matches under this method.

        ``retriever`` defaults to brute force. Every retriever in ``RETRIEVERS`` gives
        identical rankings; they differ only in speed. ``last_frames`` is how many of each
        situation's last frames are compared (None: the method's default); a learned method
        always reads the whole situation. ``on_fold`` is told what a learned method fitted
        for each held-out match (``per_fold_rankings``).
        """

        retriever = BruteForceRetriever() if retriever is None else retriever

        situations = list(corpus.situations)
        if self.fit is not None:
            if last_frames is not None:
                raise ValueError(f"{self.name} always reads the whole situation")

            return per_fold_rankings(
                situations,
                self.fit(corpus),
                retriever,
                max_neighbours,
                progress=progress,
                workers=workers,
                on_fold=on_fold,
            )

        assert self.distance is not None  # checked in __post_init__
        return cross_match_rankings(
            situations,
            self.distance(corpus.teams, last_frames),
            retriever,
            max_neighbours,
            progress=progress,
            workers=workers,
        )


# Feature caching is on: every situation key in an evaluation corpus is unique.
def _ball(_teams: Mapping[SituationKey, str], last_frames: int | None) -> DistanceFunction:
    return BallDTWDistance(last_frames=last_frames)


def _multi_agent(teams: Mapping[SituationKey, str], last_frames: int | None) -> DistanceFunction:
    return MultiAgentDistance(teams, last_frames=last_frames, cache=True)


def _end_state(teams: Mapping[SituationKey, str], last_frames: int | None) -> DistanceFunction:
    state_frames = STATE_FRAMES if last_frames is None else last_frames
    return EndStateDistance(teams, state_frames=state_frames, cache=True)


def _interaction(weights: InteractionWeights) -> BuildDistance:
    def build(teams: Mapping[SituationKey, str], last_frames: int | None) -> DistanceFunction:
        return InteractionAwareDistance(
            teams, interaction_weights=weights, last_frames=last_frames, cache=True
        )

    return build


def _play2vec(corpus: EvaluationCorpus) -> Fit:
    config = Play2VecConfig()
    situations = list(corpus.situations)
    features = precompute_features(situations, corpus.teams, config)
    mirrored = precompute_features(situations, corpus.teams, config, mirrored=True)
    return Play2VecFitter(corpus.teams, config, features, mirrored)


def _end_state_per_fold(corpus: EvaluationCorpus) -> Fit:
    sequences = raw_state_sequences(corpus.situations, corpus.teams)
    return EndStateFoldFitter(corpus.teams, sequences, "end_state")


def _end_state_dtw(corpus: EvaluationCorpus) -> Fit:
    sequences = raw_state_sequences(corpus.situations, corpus.teams)
    return EndStateFoldFitter(corpus.teams, sequences, "end_state_dtw")


def _end_state_hybrid(corpus: EvaluationCorpus) -> Fit:
    sequences = raw_state_sequences(corpus.situations, corpus.teams)
    labelled = tuple(targets(corpus.outcomes, TARGET_NAMES))
    return EndStateHybridFitter(corpus.teams, sequences, labelled)


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        Method(BALL, distance=_ball),
        Method(MULTI_AGENT, distance=_multi_agent),
        Method(INTERACTION, distance=_interaction(InteractionWeights())),
        Method("interaction_no_pressure", distance=_interaction(InteractionWeights(pressure=0.0))),
        Method("interaction_no_support", distance=_interaction(InteractionWeights(support=0.0))),
        Method(
            "interaction_no_closing_speed",
            distance=_interaction(InteractionWeights(closing_speed=0.0)),
        ),
        Method(END_STATE, distance=_end_state),
        Method("play2vec", fit=_play2vec),
        Method(END_STATE_PER_FOLD, fit=_end_state_per_fold),
        Method(END_STATE_DTW, fit=_end_state_dtw),
        Method(END_STATE_HYBRID, fit=_end_state_hybrid),
    )
}

# How each query's neighbours are found. Both give identical rankings (the cascade is
# exact: it only skips candidates its lower bound proves cannot be among the nearest);
# the cascade is faster for distances with a bound (ball, multi_agent, interaction and its
# ablations) and falls back to brute force for the others (end_state and play2vec).
BRUTE = "brute"
RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    BRUTE: BruteForceRetriever,
    "cascade": CascadeRetriever,
}

# Each ablation is compared against the full interaction distance (D6).
ABLATIONS = {name: INTERACTION for name in METHODS if name.startswith("interaction_no_")}

# Pairs that each isolate one difference between two methods, compared like the ablations:
# player interactions, fitting the scales per fold, temporal alignment on the same features,
# and what the path adds to the end state (docs/methods/end_state_dtw.md).
ISOLATED_DIFFERENCES = (
    (INTERACTION, MULTI_AGENT),
    (END_STATE_PER_FOLD, END_STATE),
    (END_STATE_DTW, END_STATE_PER_FOLD),
    (END_STATE_HYBRID, END_STATE_PER_FOLD),
    (END_STATE_HYBRID, END_STATE_DTW),
)
