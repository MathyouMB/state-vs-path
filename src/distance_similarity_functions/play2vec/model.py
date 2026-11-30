"""A learned-embedding retrieval baseline in the style of play2vec (Wang et al., KDD 2019).

Each situation becomes a fixed-length play vector in three stages: segments to tokens
(``tokens``), token embeddings (``skipgram``) and a denoising GRU
encoder-decoder (``sequence``). The distance is the Euclidean distance between play
vectors. It is fitted on data, so evaluation refits it per held-out match.

The model is not symmetric under a left-right reflection, so the mirror-invariant distance
(the default, D29) embeds each situation and its mirror image and keeps the smallest of the
four distances between them.

Stages, differences from the paper and leakage: ``docs/methods/play2vec.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.mirror import mirrored_situation
from soccer_situation_domain.situation import Situation, SituationKey

from .sequence import SequenceAutoencoder, train_autoencoder
from .skipgram import train_skipgram
from .tokens import SegmentTokenizer, segment_features


@dataclass(frozen=True)
class Play2VecConfig:
    """Hyperparameters; all are untuned defaults (docs/decisions.md, D6: no test-set tuning)."""

    segment_frames: int = 5
    vocabulary_size: int = 64
    kmeans_iterations: int = 50
    embedding_dim: int = 32
    skipgram_window: int = 2
    skipgram_negatives: int = 5
    skipgram_epochs: int = 5
    hidden: int = 64
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.005
    mask_probability: float = 0.2
    seed: int = 0


@dataclass(frozen=True)
class Play2VecModel:
    """A fitted tokeniser, token embeddings and sequence encoder."""

    config: Play2VecConfig
    tokenizer: SegmentTokenizer
    embeddings: NDArray[np.float64]  # (V, embedding_dim)
    autoencoder: SequenceAutoencoder
    training_loss: tuple[float, ...]  # mean reconstruction loss per epoch

    @classmethod
    def fit(
        cls,
        situations: Sequence[Situation],
        possessing_teams: Mapping[SituationKey, str],
        config: Play2VecConfig | None = None,
        features: Mapping[SituationKey, NDArray[np.float64]] | None = None,
    ) -> Play2VecModel:
        """Fit on ``situations``. ``features`` optionally supplies precomputed
        ``segment_features`` (at ``config.segment_frames``) so folds need not recompute them."""

        config = config or Play2VecConfig()
        if not situations:
            raise ValueError("cannot fit play2vec on no situations")
        rng = np.random.default_rng(config.seed)
        per_situation = [
            _features(situation, possessing_teams, config.segment_frames, features)
            for situation in situations
        ]
        tokenizer = SegmentTokenizer.fit(
            np.concatenate(per_situation), config.vocabulary_size, rng, config.kmeans_iterations
        )
        sentences = [tokenizer.tokens(situation_features) for situation_features in per_situation]
        embeddings = train_skipgram(
            sentences,
            tokenizer.vocabulary_size,
            config.embedding_dim,
            rng,
            window=config.skipgram_window,
            negatives=config.skipgram_negatives,
            epochs=config.skipgram_epochs,
        )
        autoencoder, history = train_autoencoder(
            sentences,
            embeddings,
            config.hidden,
            rng,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            mask_probability=config.mask_probability,
        )
        return cls(config, tokenizer, embeddings, autoencoder, tuple(history))

    def embed_features(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """(hidden,) the play vector (no noise) of one situation's segment features.

        Always encoded on its own (batch of one), so a situation's vector never depends
        on which other situations happen to be encoded alongside it.
        """

        embedded = self.embeddings[self.tokenizer.tokens(features)]
        vector: NDArray[np.float64] = self.autoencoder.encode(embedded[None])[0]
        return vector

    def embed(self, situation: Situation, possessing_team: str) -> NDArray[np.float64]:
        """(hidden,) the situation's play vector (no noise)."""

        return self.embed_features(
            segment_features(situation, possessing_team, self.config.segment_frames)
        )


def _features(
    situation: Situation,
    possessing_teams: Mapping[SituationKey, str],
    segment_frames: int,
    precomputed: Mapping[SituationKey, NDArray[np.float64]] | None,
) -> NDArray[np.float64]:
    key = (situation.match_id, situation.id)
    if precomputed is not None and key in precomputed:
        return precomputed[key]
    return segment_features(situation, possessing_teams[key], segment_frames)


def _euclidean(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Distance along the last axis; one formula for the single and the batched path."""

    out: NDArray[np.float64] = np.sqrt(((a - b) ** 2).sum(axis=-1))
    return out


@dataclass
class Play2VecDistance:
    """DistanceFunction (and BatchDistanceFunction): Euclidean distance between the
    play vectors of a fitted model; for a mirror-invariant one, the smallest distance
    between the vectors of either situation and of its mirror image.

    Vectors are cached by (match_id, situation_id), so each situation is encoded once;
    ``features`` and ``mirrored_features`` optionally supply precomputed segment features
    of the situations and of their mirror images.
    """

    model: Play2VecModel
    possessing_teams: Mapping[SituationKey, str]
    features: Mapping[SituationKey, NDArray[np.float64]] | None = None
    mirrored_features: Mapping[SituationKey, NDArray[np.float64]] | None = None
    mirror_invariant: bool = True
    _cache: dict[SituationKey, tuple[NDArray[np.float64], ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    def vector(self, situation: Situation) -> NDArray[np.float64]:
        """(hidden,) the situation's play vector."""

        return self.vectors(situation)[0]

    def vectors(self, situation: Situation) -> tuple[NDArray[np.float64], ...]:
        """The play vector, then (if mirror-invariant) the mirror image's."""

        key = (situation.match_id, situation.id)
        if key not in self._cache:
            frames = self.model.config.segment_frames
            versions = [_features(situation, self.possessing_teams, frames, self.features)]
            if self.mirror_invariant:
                mirrored = mirrored_situation(situation)
                versions.append(
                    _features(mirrored, self.possessing_teams, frames, self.mirrored_features)
                )
            self._cache[key] = tuple(self.model.embed_features(version) for version in versions)
        return self._cache[key]

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(self.distances_to(a, [b])[0])

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Equal to ``[self(query, c) for c in candidates]``, in one vectorised step."""

        if not candidates:
            return np.zeros(0)
        stacked = np.array([self.vectors(c) for c in candidates])  # (B, versions, hidden)
        query_vectors = np.array(self.vectors(query))  # (versions, hidden)
        pairs = _euclidean(stacked[:, :, None], query_vectors[None, None])
        return np.asarray(pairs.min(axis=(1, 2)), dtype=np.float64)


@dataclass(frozen=True)
class Play2VecFitter:
    """A picklable ``fit`` for ``evaluation.protocol.per_fold_rankings``.

    ``features`` (optional) holds every situation's precomputed segment features, so
    they are computed once for the whole evaluation rather than once per fold.
    """

    possessing_teams: Mapping[SituationKey, str]
    config: Play2VecConfig = field(default_factory=Play2VecConfig)
    features: Mapping[SituationKey, NDArray[np.float64]] | None = None
    mirrored_features: Mapping[SituationKey, NDArray[np.float64]] | None = None

    def __call__(self, training: Sequence[Situation]) -> Play2VecDistance:
        model = Play2VecModel.fit(training, self.possessing_teams, self.config, self.features)
        return Play2VecDistance(model, self.possessing_teams, self.features, self.mirrored_features)


def precompute_features(
    situations: Sequence[Situation],
    possessing_teams: Mapping[SituationKey, str],
    config: Play2VecConfig | None = None,
    mirrored: bool = False,
) -> dict[SituationKey, NDArray[np.float64]]:
    """Every situation's segment features (or, with ``mirrored``, its mirror image's), for
    ``Play2VecFitter(features=...)`` (or ``mirrored_features=...``)."""

    frames = (config or Play2VecConfig()).segment_frames
    return {
        (situation.match_id, situation.id): segment_features(
            mirrored_situation(situation) if mirrored else situation,
            possessing_teams[(situation.match_id, situation.id)],
            frames,
        )
        for situation in situations
    }


def fit_play2vec_distance(
    situations: Sequence[Situation],
    possessing_teams: Mapping[SituationKey, str],
    config: Play2VecConfig | None = None,
) -> Play2VecDistance:
    """Fit a model on ``situations`` and return its distance."""

    return Play2VecFitter(possessing_teams, config or Play2VecConfig())(situations)
