"""A learned-embedding retrieval baseline in the style of play2vec (Wang et al., KDD 2019).

play2vec retrieves sports plays by learning a fixed-length vector for each play and
comparing plays by the Euclidean distance between their vectors. This module follows
its three stages, re-implemented in numpy for our 5 s situations:

1. **Segments to tokens** (``play2vec_tokens``): cut the situation into short segments
   (``segment_frames``, default 5 frames = 0.2 s) and map each to one of
   ``vocabulary_size`` tokens by k-means over permutation-invariant segment features
   (ball position and movement, each team's pitch-cell occupancy and centroid movement).
2. **Token embeddings** (``play2vec_skipgram``): skip-gram with negative sampling over
   the token sequences, so tokens that occur in similar contexts get similar vectors.
3. **Play vector** (``play2vec_sequence``): a denoising GRU encoder-decoder over the
   embedded sequence; the encoder's final state is the play vector.

The distance between two situations is the Euclidean distance between their play
vectors (unitless; 0 = same vector).

Differences from the paper
--------------------------
The paper is not in ``sources/``; this follows its published description, with these
choices of ours: segment features and the k-means tokeniser are our own (the paper's
segment representation is specific to its data); the noise is input masking only;
hyperparameters are untuned defaults (``Play2VecConfig``); and the paper's index for
fast search is not built (retrieval is exhaustive, as for every other method).

Training and leakage
--------------------
The model is learned without outcome labels, but it is still fitted on data, so in
the leave-one-match-out evaluation it must be fitted once per held-out match, on the
other matches only (``evaluation.protocol.per_fold_rankings``). Input requirements
are those of ``MultiAgentDistance``: situations oriented so the possessing team attacks
+x, and a ``(match_id, situation_id) -> "Home" | "Away"`` lookup of the possessing team.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import Situation

from .play2vec_sequence import SequenceAutoencoder, train_autoencoder
from .play2vec_skipgram import train_skipgram
from .play2vec_tokens import Key, SegmentTokenizer, segment_features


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
        possessing_teams: Mapping[Key, str],
        config: Play2VecConfig | None = None,
        features: Mapping[Key, NDArray[np.float64]] | None = None,
    ) -> Play2VecModel:
        """Fit on ``situations``. ``features`` optionally supplies precomputed
        ``segment_features`` (at ``config.segment_frames``) so folds need not recompute them."""

        config = config or Play2VecConfig()
        if not situations:
            raise ValueError("cannot fit play2vec on no situations")
        rng = np.random.default_rng(config.seed)
        per_situation = [
            _features(s, possessing_teams, config.segment_frames, features) for s in situations
        ]
        tokenizer = SegmentTokenizer.fit(
            np.concatenate(per_situation), config.vocabulary_size, rng, config.kmeans_iterations
        )
        sentences = [tokenizer.tokens(f) for f in per_situation]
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
    possessing_teams: Mapping[Key, str],
    segment_frames: int,
    precomputed: Mapping[Key, NDArray[np.float64]] | None,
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
    play vectors of a fitted model.

    Vectors are cached by (match_id, situation_id), so each situation is encoded once;
    ``features`` optionally supplies precomputed segment features.
    """

    model: Play2VecModel
    possessing_teams: Mapping[Key, str]
    features: Mapping[Key, NDArray[np.float64]] | None = None
    _cache: dict[Key, NDArray[np.float64]] = field(default_factory=dict, init=False, repr=False)

    def vector(self, situation: Situation) -> NDArray[np.float64]:
        key = (situation.match_id, situation.id)
        if key not in self._cache:
            self._cache[key] = self.model.embed_features(
                _features(
                    situation,
                    self.possessing_teams,
                    self.model.config.segment_frames,
                    self.features,
                )
            )
        return self._cache[key]

    def __call__(self, a: Situation, b: Situation) -> float:
        return float(_euclidean(self.vector(a), self.vector(b)))

    def distances_to(
        self, query: Situation, candidates: Sequence[Situation]
    ) -> NDArray[np.float64]:
        """Equal to ``[self(query, c) for c in candidates]``, in one vectorised step."""

        if not candidates:
            return np.zeros(0)
        stacked = np.array([self.vector(c) for c in candidates])
        return _euclidean(stacked, self.vector(query)[None])


@dataclass(frozen=True)
class Play2VecFitter:
    """A picklable ``fit`` for ``evaluation.protocol.per_fold_rankings``.

    ``features`` (optional) holds every situation's precomputed segment features, so
    they are computed once for the whole evaluation rather than once per fold.
    """

    possessing_teams: Mapping[Key, str]
    config: Play2VecConfig = field(default_factory=Play2VecConfig)
    features: Mapping[Key, NDArray[np.float64]] | None = None

    def __call__(self, training: Sequence[Situation]) -> Play2VecDistance:
        model = Play2VecModel.fit(training, self.possessing_teams, self.config, self.features)
        return Play2VecDistance(model, self.possessing_teams, self.features)


def precompute_features(
    situations: Sequence[Situation],
    possessing_teams: Mapping[Key, str],
    config: Play2VecConfig | None = None,
) -> dict[Key, NDArray[np.float64]]:
    """Every situation's segment features, for ``Play2VecFitter(features=...)``."""

    frames = (config or Play2VecConfig()).segment_frames
    return {
        (s.match_id, s.id): segment_features(s, possessing_teams[(s.match_id, s.id)], frames)
        for s in situations
    }


def fit_play2vec_distance(
    situations: Sequence[Situation],
    possessing_teams: Mapping[Key, str],
    config: Play2VecConfig | None = None,
) -> Play2VecDistance:
    """Fit a model on ``situations`` and return its distance."""

    return Play2VecFitter(possessing_teams, config or Play2VecConfig())(situations)
