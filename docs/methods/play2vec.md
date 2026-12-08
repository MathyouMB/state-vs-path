# play2vec baseline

Code: `src/core/domain/distance_similarity_functions/play2vec/` (`Play2VecDistance` in `model.py`).

play2vec retrieves sports plays by learning a fixed-length vector for each play and
comparing plays by the Euclidean distance between their vectors. This module follows
its three stages, re-implemented in numpy for our 5 s situations:

1. **Segments to tokens** (`play2vec/tokens`): cut the situation into short segments
   (`segment_frames`, default 5 frames = 0.2 s) and map each to one of
   `vocabulary_size` tokens by k-means over permutation-invariant segment features
   (ball position and movement, each team's pitch-cell occupancy and centroid movement).
2. **Token embeddings** (`play2vec/skipgram`): skip-gram with negative sampling over
   the token sequences, so tokens that occur in similar contexts get similar vectors.
3. **Play vector** (`play2vec/sequence`): a denoising GRU encoder-decoder over the
   embedded sequence; the encoder's final state is the play vector.

The distance between two situations is the Euclidean distance between their play
vectors (unitless; 0 = same vector).

## Differences from the paper

The paper is not in `sources/`; this follows its published description, with these
choices of ours: segment features and the k-means tokeniser are our own (the paper's
segment representation is specific to its data); the noise is input masking only;
hyperparameters are untuned defaults (`Play2VecConfig`); and the paper's index for
fast search is not built (retrieval is exhaustive, as for every other method).

## Training and leakage

The model is learned without outcome labels, but it is still fitted on data, so in
the leave-one-match-out evaluation it must be fitted once per held-out match, on the
other matches only (`evaluation.protocol.per_fold_rankings`). Input requirements
are those of `MultiAgentDistance`: situations oriented so the possessing team attacks
+x, and a `(match_id, situation_id) -> "Home" | "Away"` lookup of the possessing team.
