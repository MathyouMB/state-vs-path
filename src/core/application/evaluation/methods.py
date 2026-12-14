"""The retrieval methods the evaluation compares, by name.

    ball                           ball-only DTW: StratAlign 1.0, the baseline
    multi_agent                    ball + team shape
    interaction                    multi-agent + pressure, support, closing speed
    interaction_no_pressure        the interaction distance with one group's weight 0
    interaction_no_support           (the ablations; each is compared against
    interaction_no_closing_speed      `interaction`)
    end_state                      ball, teams and carrier in the window's last 0.2 s
    play2vec                       learned-embedding baseline, refitted per held-out match

A method either is a fixed distance, ranked with ``cross_match_rankings``, or is
learned from data and refitted for each held-out match on the other matches only
(``per_fold_rankings``). ``Method.rank`` hides the difference.

A fixed distance can be told to compare only a situation's last frames (``last_frames``).
By default the DTW distances compare all of it and ``end_state`` averages the last 0.2 s.
A DTW distance can also be given its band (``band_frames``): 0 compares frame t with frame t
only, without DTW. By default it is 0.4 s.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from distance_similarity_functions import (
    DEFAULT_WINDOW_FRAMES,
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
)
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever, CascadeRetriever, Retriever
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import SituationKey

from .protocol import Fit, Rankings, cross_match_rankings, per_fold_rankings

BALL = "ball"
INTERACTION = "interaction"
END_STATE = "end_state"

Progress = Callable[[int, int], None]
# A distance for a corpus, from its possessing teams, how many of each situation's last frames
# to compare and its DTW band in frames (None: the distance's default for either).
BuildDistance = Callable[[Mapping[SituationKey, str], int | None, int | None], DistanceFunction]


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
        band_frames: int | None = None,
    ) -> Rankings:
        """Each situation's nearest situations from other matches under this method.

        ``retriever`` defaults to brute force. Every retriever in ``RETRIEVERS`` gives
        identical rankings; they differ only in speed. ``last_frames`` is how many of each
        situation's last frames are compared and ``band_frames`` the DTW band (None: the
        method's default for either); a learned method always reads the whole situation.
        """

        retriever = BruteForceRetriever() if retriever is None else retriever

        situations = list(corpus.situations)
        if self.fit is not None:
            if last_frames is not None or band_frames is not None:
                raise ValueError(f"{self.name} always reads the whole situation")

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
            self.distance(corpus.teams, last_frames, band_frames),
            retriever,
            max_neighbours,
            progress=progress,
            workers=workers,
        )


# Feature caching is on: every situation key in an evaluation corpus is unique.
def window(band_frames: int | None) -> int:
    """The DTW band of a DTW distance: ``band_frames``, or the distances' default."""

    return DEFAULT_WINDOW_FRAMES if band_frames is None else band_frames


def _ball(
    _teams: Mapping[SituationKey, str], last_frames: int | None, band_frames: int | None
) -> DistanceFunction:
    return BallDTWDistance(window=window(band_frames), last_frames=last_frames)


def _multi_agent(
    teams: Mapping[SituationKey, str], last_frames: int | None, band_frames: int | None
) -> DistanceFunction:
    return MultiAgentDistance(
        teams, window=window(band_frames), last_frames=last_frames, cache=True
    )


def _end_state(
    teams: Mapping[SituationKey, str], last_frames: int | None, band_frames: int | None
) -> DistanceFunction:
    if band_frames is not None:
        raise ValueError(f"{END_STATE} compares one state, so it has no DTW band")

    state_frames = STATE_FRAMES if last_frames is None else last_frames
    return EndStateDistance(teams, state_frames=state_frames, cache=True)


def _interaction(weights: InteractionWeights) -> BuildDistance:
    def build(
        teams: Mapping[SituationKey, str], last_frames: int | None, band_frames: int | None
    ) -> DistanceFunction:
        return InteractionAwareDistance(
            teams,
            window=window(band_frames),
            interaction_weights=weights,
            last_frames=last_frames,
            cache=True,
        )

    return build


def _play2vec(corpus: EvaluationCorpus) -> Fit:
    config = Play2VecConfig()
    situations = list(corpus.situations)
    features = precompute_features(situations, corpus.teams, config)
    mirrored = precompute_features(situations, corpus.teams, config, mirrored=True)
    return Play2VecFitter(corpus.teams, config, features, mirrored)


METHODS: dict[str, Method] = {
    m.name: m
    for m in (
        Method(BALL, distance=_ball),
        Method("multi_agent", distance=_multi_agent),
        Method(INTERACTION, distance=_interaction(InteractionWeights())),
        Method("interaction_no_pressure", distance=_interaction(InteractionWeights(pressure=0.0))),
        Method("interaction_no_support", distance=_interaction(InteractionWeights(support=0.0))),
        Method(
            "interaction_no_closing_speed",
            distance=_interaction(InteractionWeights(closing_speed=0.0)),
        ),
        Method(END_STATE, distance=_end_state),
        Method("play2vec", fit=_play2vec),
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
