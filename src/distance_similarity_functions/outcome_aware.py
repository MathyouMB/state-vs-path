"""Outcome-aware distance: the end state, and the outcomes a model predicts from it.

Each situation has a *state*: its normalised end-state features (``end_state``). An
``OutcomeModel`` fitted on labelled situations predicts every outcome's class
probabilities from a state. The distance between situations a and b is

    sqrt(|state_a - state_b|^2 + OUTCOME_WEIGHT * sum over outcomes |sqrt(p_a) - sqrt(p_b)|^2)

so two situations are close when they look alike and the model expects the same of them.
With ``OUTCOME_WEIGHT`` 0 it would be ``EndStateDistance``. It is one Euclidean distance
over the state followed by the weighted root probabilities, computed by the DTW engine
as a single frame (``GroupedCostDistance``), and it is mirror-invariant by default
(``mirror``, D29).

The distance is learned. ``OutcomeAwareFitter`` fits it on the situations whose outcomes
it may use: in the evaluation, every match but the held-out one (D6). Situations must
already be oriented so the team in possession attacks +x, as for ``EndStateDistance``.

The model, the weight and how they were chosen: ``docs/methods/outcome_aware.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from soccer_situation_domain.situation import Situation, SituationKey, situation_key
from soccer_situation_domain.tracking import TrackingSequence

from .dtw.banded import CostTerm, grouped_cost_dtw, in_chunks
from .end_state import FEATURE_NAMES as STATE_NAMES
from .end_state import MIRROR_COLUMNS, end_state_features, normalize_state
from .mirror import nearer, query_versions

# The state columns a left-right reflection leaves unchanged.
MIRROR_EVEN_COLUMNS = tuple(i for i in range(len(STATE_NAMES)) if i not in MIRROR_COLUMNS)

OUTCOME_WEIGHT = 50.0
INVERSE_REGULARIZATION = 0.01
MAX_SOLVER_ITERATIONS = 5000

# One outcome's class index per situation; None where the outcome is undefined.
OutcomeLabels = Mapping[SituationKey, int | None]


def state_features(tracking: TrackingSequence, possessing_team: str) -> NDArray[np.float64]:
    """(len(STATE_NAMES),) the normalised end state. Raises like ``end_state_features``."""

    return normalize_state(end_state_features(tracking, possessing_team))


def precompute_states(
    situations: Sequence[Situation], possessing_teams: Mapping[SituationKey, str]
) -> dict[SituationKey, NDArray[np.float64]]:
    """Every situation's ``state_features``, for ``OutcomeAwareFitter(states=...)``."""

    return {
        situation_key(s): state_features(s.tracking, possessing_teams[situation_key(s)])
        for s in situations
    }


def model_inputs(states: NDArray[np.float64]) -> NDArray[np.float64]:
    """(n, F) what the outcome model reads from (n, len(STATE_NAMES)) states.

    The columns a reflection leaves unchanged, then every column squared: a state and its
    mirror image have the same inputs, so the model predicts the same for both.
    """

    return np.hstack([states[:, MIRROR_EVEN_COLUMNS], states**2])


@dataclass(frozen=True, eq=False)
class OutcomeModel:
    """Regularised logistic regressions that predict each outcome's classes from a state."""

    classifiers: tuple[LogisticRegression, ...]
    input_mean: NDArray[np.float64]
    input_scale: NDArray[np.float64]

    @classmethod
    def fit(
        cls, states: NDArray[np.float64], labels: Sequence[Sequence[int | None]]
    ) -> OutcomeModel:
        """Fit one classifier per outcome, on the states whose label is defined.

        ``labels[o][i]`` is the class of ``states[i]`` for outcome ``o``, or None. An
        outcome with fewer than two classes among its labels gets no classifier.
        """

        if len(states) == 0:
            raise ValueError("need at least one state to fit the outcome model")
        inputs = model_inputs(states)
        mean = inputs.mean(axis=0)
        spread = inputs.std(axis=0)
        scale = np.where(spread > 0, spread, 1.0)
        standardized = (inputs - mean) / scale
        classifiers = []
        for outcome_labels in labels:
            if len(outcome_labels) != len(states):
                raise ValueError(
                    f"expected {len(states)} labels per outcome, got {len(outcome_labels)}"
                )
            defined = [row for row, label in enumerate(outcome_labels) if label is not None]
            classes = np.array([outcome_labels[row] for row in defined], dtype=np.int64)
            if len(np.unique(classes)) < 2:
                continue
            classifier = LogisticRegression(
                C=INVERSE_REGULARIZATION, max_iter=MAX_SOLVER_ITERATIONS
            )
            classifiers.append(classifier.fit(standardized[defined], classes))
        return cls(tuple(classifiers), mean, scale)

    @property
    def classes(self) -> int:
        """The number of classes predicted, over every outcome with a classifier."""

        return sum(len(classifier.classes_) for classifier in self.classifiers)

    def root_probabilities(self, states: NDArray[np.float64]) -> NDArray[np.float64]:
        """(n, classes) square roots of the predicted probabilities of every outcome's
        classes."""

        standardized = (model_inputs(states) - self.input_mean) / self.input_scale
        roots = [
            np.sqrt(np.asarray(classifier.predict_proba(standardized), dtype=np.float64))
            for classifier in self.classifiers
        ]
        return np.hstack(roots) if roots else np.empty((len(states), 0))


@dataclass(frozen=True)
class OutcomeAwareDistance:
    """DistanceFunction: Euclidean distance between two situations' states and predicted
    outcomes.

    Situations must be in canonical attacking-direction coordinates.
    ``possessing_teams`` maps ``(situation.match_id, situation.id)`` to the team in
    possession, "Home" or "Away". ``states`` optionally supplies ``state_features`` by
    situation key; only use it when the key identifies one fixed situation (as in an
    evaluation run).
    """

    model: OutcomeModel
    possessing_teams: Mapping[SituationKey, str] = field(repr=False)
    states: Mapping[SituationKey, NDArray[np.float64]] | None = field(
        default=None, repr=False, compare=False
    )
    mirror_invariant: bool = True
    _precomputed: dict[SituationKey, NDArray[np.float64]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.states:
            keys = list(self.states)
            vectors = self._representations(np.array([self.states[key] for key in keys]))
            self._precomputed.update(zip(keys, vectors, strict=True))

    def _representations(self, states: NDArray[np.float64]) -> NDArray[np.float64]:
        roots = self.model.root_probabilities(states)
        return np.hstack([states, np.sqrt(OUTCOME_WEIGHT) * roots])

    def representation(self, situation: Situation) -> NDArray[np.float64]:
        """(width,) what the distance compares: the state, then the weighted root
        probabilities of the outcomes the model predicts for it."""

        key = situation_key(situation)
        if key in self._precomputed:
            return self._precomputed[key]
        if key not in self.possessing_teams:
            raise KeyError(f"no possessing team for situation {key}")
        state = state_features(situation.tracking, self.possessing_teams[key])
        vector: NDArray[np.float64] = self._representations(state[None])[0]
        return vector

    @property
    def width(self) -> int:
        """The number of columns of a representation."""

        return len(STATE_NAMES) + self.model.classes

    @property
    def window(self) -> int:
        """No warping band: the one frame is compared with the other's."""

        return 0

    @property
    def mirror_columns(self) -> tuple[int, ...]:
        """The state's y features, or none if the distance is not mirror-invariant."""

        return MIRROR_COLUMNS if self.mirror_invariant else ()

    def frame_features(self, situation: Situation) -> NDArray[np.float64]:
        """(1, width): the representation as the one frame ``cost_terms`` reads."""

        return self.representation(situation)[None]

    def cost_terms(self, features: int) -> list[CostTerm]:
        """The Euclidean distance over every representation column, as one ``norm`` term."""

        if features != self.width:
            raise ValueError(f"expected {self.width} feature columns, got {features}")
        return [CostTerm(tuple(range(features)), 1.0, "norm")]

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """``[self(query, c) for c in candidates]``, scored in batches by the DTW kernel."""

        versions = query_versions(self.frame_features(query), self.mirror_columns)
        if not candidates:
            return np.empty(0)
        terms = self.cost_terms(self.width)

        def chunk(batch: Sequence[Situation]) -> NDArray[np.float64]:
            stacked = np.stack([self.frame_features(candidate) for candidate in batch], axis=-1)
            return nearer(
                [grouped_cost_dtw(version, stacked, terms, self.window) for version in versions]
            )

        return in_chunks(chunk, candidates)


@dataclass(frozen=True)
class OutcomeAwareFitter:
    """A picklable ``fit`` for ``evaluation.protocol.per_fold_rankings``.

    ``labels`` holds one ``OutcomeLabels`` per outcome. ``states`` (optional) holds every
    situation's precomputed ``state_features``, so they are computed once for the whole
    evaluation rather than once per fold. The fitted model reads the outcomes of the
    training situations only.
    """

    possessing_teams: Mapping[SituationKey, str]
    labels: Sequence[OutcomeLabels]
    states: Mapping[SituationKey, NDArray[np.float64]] | None = None

    def __call__(self, training: Sequence[Situation]) -> OutcomeAwareDistance:
        keys = [situation_key(s) for s in training]
        training_states = np.array([self._state(s) for s in training])
        training_labels = [[outcome.get(key) for key in keys] for outcome in self.labels]
        model = OutcomeModel.fit(training_states, training_labels)
        return OutcomeAwareDistance(model, self.possessing_teams, self.states)

    def _state(self, situation: Situation) -> NDArray[np.float64]:
        key = situation_key(situation)
        if self.states is not None and key in self.states:
            return self.states[key]
        return state_features(situation.tracking, self.possessing_teams[key])
