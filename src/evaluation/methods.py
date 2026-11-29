"""The retrieval methods the evaluation compares, by name.

    ball                           ball-only DTW: StratAlign 1.0, the baseline
    multi_agent                    ball + team shape
    interaction                    multi-agent + pressure, support, closing speed
    interaction_no_pressure        the interaction distance with one group's weight 0
    interaction_no_support           (the ablations; each is compared against
    interaction_no_closing_speed      `interaction`)
    end_state                      ball, teams and carrier in the window's last 0.2 s
    outcome_aware                  end_state plus the outcomes a model predicts from it;
                                     refitted per held-out match
    play2vec                       learned-embedding baseline, refitted per held-out match

A method either is a fixed distance, ranked with ``cross_match_rankings``, or is
learned from data and refitted for each held-out match on the other matches only
(``per_fold_rankings``). ``Method.rank`` hides the difference. ``outcome_aware`` learns
from the outcomes of those other matches: always all three D6 targets, whichever targets
the run scores.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance, InteractionWeights
from distance_similarity_functions.multi_agent import MultiAgentDistance
from distance_similarity_functions.outcome_aware import OutcomeAwareFitter, precompute_states
from distance_similarity_functions.play2vec.model import (
    Play2VecConfig,
    Play2VecFitter,
    precompute_features,
)
from nearest_neighbor_retrieval_algorithms.base import Retriever
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from nearest_neighbor_retrieval_algorithms.cascade import CascadeRetriever
from soccer_situation_domain.situation import SituationKey

from .corpus import EvaluationCorpus
from .protocol import Fit, Rankings, cross_match_rankings, per_fold_rankings
from .targets import targets

BALL = "ball"
INTERACTION = "interaction"
END_STATE = "end_state"
OUTCOME_AWARE = "outcome_aware"

Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class Method:
    """One method: how to build its distance (or its per-fold fit) for a corpus."""

    name: str
    distance: Callable[[Mapping[SituationKey, str]], DistanceFunction] | None = None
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
    ) -> Rankings:
        """Each situation's nearest situations from other matches under this method.

        ``retriever`` defaults to brute force. Every retriever in ``RETRIEVERS`` gives
        identical rankings; they differ only in speed.
        """

        retriever = BruteForceRetriever() if retriever is None else retriever

        situations = list(corpus.situations)
        if self.fit is not None:
            return per_fold_rankings(
                situations,
                self.fit(corpus),
                retriever,
                max_neighbours,
                progress=progress,
                workers=workers,
            )
        assert self.distance is not None  # checked in __post_init__
        return cross_match_rankings(
            situations,
            self.distance(corpus.teams),
            retriever,
            max_neighbours,
            progress=progress,
            workers=workers,
        )


# Feature caching is on: every situation key in an evaluation corpus is unique.
def _multi_agent(teams: Mapping[SituationKey, str]) -> DistanceFunction:
    return MultiAgentDistance(teams, cache=True)


def _end_state(teams: Mapping[SituationKey, str]) -> DistanceFunction:
    return EndStateDistance(teams, cache=True)


def _interaction(
    weights: InteractionWeights,
) -> Callable[[Mapping[SituationKey, str]], DistanceFunction]:
    def build(teams: Mapping[SituationKey, str]) -> DistanceFunction:
        return InteractionAwareDistance(teams, interaction_weights=weights, cache=True)

    return build


def _outcome_aware(corpus: EvaluationCorpus) -> Fit:
    states = precompute_states(list(corpus.situations), corpus.teams)
    labels = [target.labels for target in targets(corpus.outcomes)]
    return OutcomeAwareFitter(corpus.teams, labels, states)


def _play2vec(corpus: EvaluationCorpus) -> Fit:
    config = Play2VecConfig()
    situations = list(corpus.situations)
    features = precompute_features(situations, corpus.teams, config)
    mirrored = precompute_features(situations, corpus.teams, config, mirrored=True)
    return Play2VecFitter(corpus.teams, config, features, mirrored)


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        Method(BALL, distance=lambda _: BallDTWDistance()),
        Method("multi_agent", distance=_multi_agent),
        Method(INTERACTION, distance=_interaction(InteractionWeights())),
        Method("interaction_no_pressure", distance=_interaction(InteractionWeights(pressure=0.0))),
        Method("interaction_no_support", distance=_interaction(InteractionWeights(support=0.0))),
        Method(
            "interaction_no_closing_speed",
            distance=_interaction(InteractionWeights(closing_speed=0.0)),
        ),
        Method(END_STATE, distance=_end_state),
        Method(OUTCOME_AWARE, fit=_outcome_aware),
        Method("play2vec", fit=_play2vec),
    )
}

# How each query's neighbours are found. Both give identical rankings (the cascade is
# exact: it only skips candidates its lower bound proves cannot be among the nearest);
# the cascade is faster for distances with a bound (ball, multi_agent, interaction and its
# ablations) and falls back to brute force for the others (end_state, outcome_aware,
# play2vec).
BRUTE = "brute"
RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    BRUTE: BruteForceRetriever,
    "cascade": CascadeRetriever,
}

# Each ablation is compared against its full distance (D6): the interaction distance
# without one group, and the outcome-aware distance without its outcome term (end_state).
ABLATIONS = {
    **{name: INTERACTION for name in METHODS if name.startswith("interaction_no_")},
    END_STATE: OUTCOME_AWARE,
}
