"""play2vec step 3: a denoising sequence encoder-decoder that turns a token sequence into one vector.

Model (numpy, trained by backpropagation through time with Adam)
----------------------------------------------------------------
- Input: a situation's token sequence, each token replaced by its (fixed) skip-gram
  embedding. Noise: during training each input position is blanked (set to the zero
  vector) with probability ``mask_probability``.
- Encoder: a GRU over the noisy embeddings. Its final hidden state is the situation's
  vector (the "play vector").
- Decoder: a GRU started from that hidden state, fed the clean embedding of the
  previous token (zeros at the first step, i.e. teacher forcing), with a softmax over
  the vocabulary that must reproduce the *clean* token at every step.
- Loss: mean cross-entropy per token. Gradients are clipped to a global norm of
  ``CLIP_NORM``.

Because the decoder must rebuild the whole sequence from the final encoder state,
that state has to summarise the situation; because the input is corrupted, nearby
sequences are pushed to nearby states. At inference no noise is applied.

GRU cell (per step; ``*`` is elementwise):
    z = s(x Wz + h Uz + bz)          update gate
    r = s(x Wr + h Ur + br)          reset gate
    n = tanh(x Wn + bxn + r * (h Un + bhn))
    h' = (1 - z) * n + z * h
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
CLIP_NORM = 5.0
# Adam's default decay rates for the gradient's running mean and square, and its epsilon
# (Kingma and Ba, 2015).
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
MIN_PROBABILITY = 1e-300  # a smaller probability is raised to this before its log is taken


def _sigmoid(x: Array) -> Array:
    out: Array = 0.5 * (1.0 + np.tanh(0.5 * x))
    return out


@dataclass
class GRUParams:
    wx: Array  # (D, 3H)
    uh: Array  # (H, 3H)
    bx: Array  # (3H,)
    bh: Array  # (3H,)

    @classmethod
    def init(cls, input_dim: int, hidden: int, rng: np.random.Generator) -> GRUParams:
        bound = 1.0 / np.sqrt(hidden)
        return cls(
            wx=rng.uniform(-bound, bound, (input_dim, 3 * hidden)),
            uh=rng.uniform(-bound, bound, (hidden, 3 * hidden)),
            bx=np.zeros(3 * hidden),
            bh=np.zeros(3 * hidden),
        )

    def arrays(self) -> list[Array]:
        return [self.wx, self.uh, self.bx, self.bh]


@dataclass(frozen=True)
class _StepCache:
    x: Array
    h_prev: Array
    z: Array
    r: Array
    n: Array
    gh_n: Array


def gru_forward(params: GRUParams, x: Array, h0: Array) -> tuple[Array, list[_StepCache]]:
    """(B, T, H) hidden states for inputs (B, T, D) from h0 (B, H), plus the caches."""

    hidden = h0.shape[1]
    h = h0
    states = np.empty((x.shape[0], x.shape[1], hidden))
    caches = []
    for t in range(x.shape[1]):
        gx = x[:, t] @ params.wx + params.bx
        gh = h @ params.uh + params.bh

        z = _sigmoid(gx[:, :hidden] + gh[:, :hidden])
        r = _sigmoid(gx[:, hidden : 2 * hidden] + gh[:, hidden : 2 * hidden])
        gh_n = gh[:, 2 * hidden :]
        n = np.tanh(gx[:, 2 * hidden :] + r * gh_n)

        caches.append(_StepCache(x[:, t], h, z, r, n, gh_n))
        h = (1 - z) * n + z * h
        states[:, t] = h

    return states, caches


def gru_backward(
    params: GRUParams, caches: list[_StepCache], d_states: Array
) -> tuple[list[Array], Array, Array]:
    """Gradients (wx, uh, bx, bh), d inputs (B, T, D) and d h0 (B, H) for d loss / d states."""

    grads = [np.zeros_like(array) for array in params.arrays()]
    d_x = np.empty((d_states.shape[0], len(caches), params.wx.shape[0]))
    d_h = np.zeros_like(d_states[:, 0])
    for t in range(len(caches) - 1, -1, -1):
        cache = caches[t]
        d_out = d_h + d_states[:, t]

        d_z = d_out * (cache.h_prev - cache.n)
        d_n = d_out * (1 - cache.z)
        d_h = d_out * cache.z

        d_an = d_n * (1 - cache.n**2)
        d_r = d_an * cache.gh_n
        d_az = d_z * cache.z * (1 - cache.z)
        d_ar = d_r * cache.r * (1 - cache.r)

        d_gx = np.concatenate([d_az, d_ar, d_an], axis=1)
        d_gh = np.concatenate([d_az, d_ar, d_an * cache.r], axis=1)

        grads[0] += cache.x.T @ d_gx
        grads[1] += cache.h_prev.T @ d_gh
        grads[2] += d_gx.sum(axis=0)
        grads[3] += d_gh.sum(axis=0)

        d_x[:, t] = d_gx @ params.wx.T
        d_h = d_h + d_gh @ params.uh.T

    return grads, d_x, d_h


@dataclass
class SequenceAutoencoder:
    """Encoder GRU, decoder GRU and the decoder's output layer."""

    encoder: GRUParams
    decoder: GRUParams
    out_w: Array  # (H, V)
    out_b: Array  # (V,)

    @classmethod
    def init(
        cls, embedding_dim: int, hidden: int, vocabulary_size: int, rng: np.random.Generator
    ) -> SequenceAutoencoder:
        bound = 1.0 / np.sqrt(hidden)
        return cls(
            encoder=GRUParams.init(embedding_dim, hidden, rng),
            decoder=GRUParams.init(embedding_dim, hidden, rng),
            out_w=rng.uniform(-bound, bound, (hidden, vocabulary_size)),
            out_b=np.zeros(vocabulary_size),
        )

    @property
    def hidden(self) -> int:
        return int(self.encoder.uh.shape[0])

    def arrays(self) -> list[Array]:
        return [*self.encoder.arrays(), *self.decoder.arrays(), self.out_w, self.out_b]

    def encode(self, inputs: Array) -> Array:
        """(B, H) final encoder states for embedded sequences (B, T, D)."""

        states, _ = gru_forward(self.encoder, inputs, np.zeros((len(inputs), self.hidden)))
        return states[:, -1]

    def loss_and_gradients(
        self, noisy: Array, clean: Array, targets: NDArray[np.int64]
    ) -> tuple[float, list[Array]]:
        """Mean token cross-entropy and its gradient w.r.t. ``arrays()``.

        noisy, clean: (B, T, D) corrupted encoder input and clean embeddings;
        targets: (B, T) the clean tokens.
        """

        batch, steps = targets.shape
        encoder_states, encoder_caches = gru_forward(
            self.encoder, noisy, np.zeros((batch, self.hidden))
        )
        code = encoder_states[:, -1]
        shifted = np.concatenate([np.zeros_like(clean[:, :1]), clean[:, :-1]], axis=1)
        decoder_states, decoder_caches = gru_forward(self.decoder, shifted, code)

        logits = decoder_states @ self.out_w + self.out_b  # (B, T, V)
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)

        batch_index, step_index = np.meshgrid(np.arange(batch), np.arange(steps), indexing="ij")
        picked = probs[batch_index, step_index, targets]
        loss = float(-np.log(np.maximum(picked, MIN_PROBABILITY)).mean())

        d_logits = probs
        d_logits[batch_index, step_index, targets] -= 1.0
        d_logits /= batch * steps

        d_out_w = np.einsum("bth,btv->hv", decoder_states, d_logits)
        d_out_b = d_logits.sum(axis=(0, 1))
        d_decoder_states = d_logits @ self.out_w.T

        decoder_grads, _, d_code = gru_backward(self.decoder, decoder_caches, d_decoder_states)
        d_encoder_states = np.zeros_like(encoder_states)
        d_encoder_states[:, -1] = d_code
        encoder_grads, _, _ = gru_backward(self.encoder, encoder_caches, d_encoder_states)
        return loss, [*encoder_grads, *decoder_grads, d_out_w, d_out_b]


class _Adam:
    def __init__(self, arrays: list[Array], learning_rate: float) -> None:
        self.arrays = arrays
        self.learning_rate = learning_rate
        self.m = [np.zeros_like(array) for array in arrays]
        self.v = [np.zeros_like(array) for array in arrays]
        self.t = 0

    def step(self, grads: list[Array]) -> None:
        norm = float(np.sqrt(sum(float((gradient * gradient).sum()) for gradient in grads)))
        if norm > CLIP_NORM:
            grads = [gradient * (CLIP_NORM / norm) for gradient in grads]

        self.t += 1
        for i, gradient in enumerate(grads):  # update in place: the arrays are the model's own
            self.m[i][...] = ADAM_BETA1 * self.m[i] + (1 - ADAM_BETA1) * gradient
            self.v[i][...] = ADAM_BETA2 * self.v[i] + (1 - ADAM_BETA2) * gradient * gradient

            m_hat = self.m[i] / (1 - ADAM_BETA1**self.t)
            v_hat = self.v[i] / (1 - ADAM_BETA2**self.t)
            update = self.learning_rate * m_hat / (np.sqrt(v_hat) + ADAM_EPSILON)
            self.arrays[i][...] = self.arrays[i] - update


def train_autoencoder(
    sequences: Sequence[NDArray[np.int64]],
    embeddings: Array,
    hidden: int,
    rng: np.random.Generator,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.005,
    mask_probability: float = 0.2,
) -> tuple[SequenceAutoencoder, list[float]]:
    """The trained model and the mean training loss of each epoch.

    Sequences are batched with others of the same length, so lengths may differ.
    """

    if not 0.0 <= mask_probability < 1.0:
        raise ValueError(f"mask_probability must be in [0, 1), got {mask_probability}")

    model = SequenceAutoencoder.init(embeddings.shape[1], hidden, len(embeddings), rng)
    optimiser = _Adam(model.arrays(), learning_rate)
    by_length: dict[int, list[int]] = {}
    for index, sequence in enumerate(sequences):
        by_length.setdefault(len(sequence), []).append(index)

    history = []
    for _ in range(epochs):
        batches = []
        for length in sorted(by_length):
            members = rng.permutation(by_length[length])
            batches += [members[i : i + batch_size] for i in range(0, len(members), batch_size)]

        losses, weights = [], []
        for batch_index in rng.permutation(len(batches)):
            targets = np.array([sequences[index] for index in batches[batch_index]], dtype=np.int64)
            clean = embeddings[targets]
            keep = rng.random(targets.shape) >= mask_probability

            loss, grads = model.loss_and_gradients(clean * keep[..., None], clean, targets)
            optimiser.step(grads)
            losses.append(loss)
            weights.append(targets.size)

        history.append(float(np.average(losses, weights=weights)))

    return model, history
