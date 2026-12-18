"""play2vec step 2: token embeddings by skip-gram with negative sampling (word2vec).

Each situation is a "sentence" of segment tokens. For every token and every other
token within ``window`` positions of it, the model raises the score of the observed
(centre, context) pair and lowers the score of ``negatives`` context tokens drawn
from the unigram distribution raised to the 3/4 power (Mikolov et al., 2013):

    loss = -log s(u_ctx . v_centre) - sum_neg log s(-u_neg . v_centre)

Tokens that occur in similar surroundings, i.e. game states that lead into and out
of similar game states, end up with similar vectors. The centre vectors ``v`` are
the embeddings used downstream. Trained by mini-batch SGD with a linearly decaying
learning rate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

NOISE_POWER = 0.75  # negatives are drawn from the unigram counts raised to this power
MIN_LEARNING_RATE_SHARE = 1e-4  # the decaying learning rate never falls below this share


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """The logistic function, written with tanh so it never overflows."""

    out: NDArray[np.float64] = 0.5 * (1.0 + np.tanh(0.5 * x))
    return out


def context_pairs(sentences: Sequence[NDArray[np.int64]], window: int) -> NDArray[np.int64]:
    """(P, 2) every (centre, context) pair at most ``window`` positions apart."""

    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    pairs = []
    for tokens in sentences:
        for offset in range(1, window + 1):
            if len(tokens) > offset:
                earlier, later = tokens[:-offset], tokens[offset:]
                pairs += [np.column_stack([earlier, later]), np.column_stack([later, earlier])]

    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)

    return np.concatenate(pairs).astype(np.int64)


def train_skipgram(
    sentences: Sequence[NDArray[np.int64]],
    vocabulary_size: int,
    dim: int,
    rng: np.random.Generator,
    window: int = 2,
    negatives: int = 5,
    epochs: int = 5,
    learning_rate: float = 0.05,
    batch_size: int = 256,
) -> NDArray[np.float64]:
    """(vocabulary_size, dim) token embeddings; tokens never seen keep their random start."""

    pairs = context_pairs(sentences, window)
    centre_vectors = (rng.random((vocabulary_size, dim)) - 0.5) / dim
    context_vectors = np.zeros((vocabulary_size, dim))
    if len(pairs) == 0:
        return centre_vectors

    counts = np.bincount(np.concatenate(list(sentences)), minlength=vocabulary_size)
    noise = counts.astype(np.float64) ** NOISE_POWER
    noise /= noise.sum()

    batches_per_epoch = -(-len(pairs) // batch_size)  # rounded up
    total_steps = epochs * batches_per_epoch
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        for start in range(0, len(pairs), batch_size):
            rate = learning_rate * max(MIN_LEARNING_RATE_SHARE, 1.0 - step / total_steps)
            step += 1

            batch = pairs[order[start : start + batch_size]]
            centre, positive = batch[:, 0], batch[:, 1]
            negative = rng.choice(vocabulary_size, size=(len(batch), negatives), p=noise)
            context = np.column_stack([positive, negative])  # (B, 1 + negatives)
            sign = np.concatenate([[1.0], -np.ones(negatives)])

            v = centre_vectors[centre]  # (B, d)
            u = context_vectors[context]  # (B, 1 + n, d)
            score = np.einsum("bd,bkd->bk", v, u)

            # d(loss)/d(score) for -log s(sign * score)
            grad_score = -sign * sigmoid(-sign * score)  # (B, 1 + n)
            grad_v = np.einsum("bk,bkd->bd", grad_score, u)
            grad_u = grad_score[:, :, None] * v[:, None, :]

            np.add.at(centre_vectors, centre, -rate * grad_v)
            np.add.at(context_vectors, context, -rate * grad_u)

    return centre_vectors
