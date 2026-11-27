# distance_similarity_functions

Ways to measure how similar two soccer situations are (lower distance = more
similar). Each one implements `DistanceFunction` from `base.py`, so they can be
swapped and compared.

- `base.py`: the `DistanceFunction` interface
- `ball_dtw.py`: `BallDTWDistance`, DTW over ball x/y with a Sakoe–Chiba
  window (default 10 frames). Score = cumulative cost / length, i.e. mean
  metres per frame. Rejects missing ball positions.
- `multi_agent.py`: `MultiAgentDistance`, one DTW over ball + team shape
  (centroids, compactness, width/depth, defensive line) for attackers and
  defenders. Needs a `(match_id, situation_id) -> team` lookup for the team in
  possession, and situations oriented first (`pitch_orientation`) so that team
  attacks +x. Unitless score; see the module docstring.
- `interaction.py`: `InteractionAwareDistance`, the multi-agent features plus
  ball-carrier interactions (pressure, teammate support, closing speed) in one
  DTW. Same team lookup and orientation requirement; frames with no confident
  carrier are marked unassigned, never zero-filled. Local scales (10 m, 20 m,
  10 m/s); `carrier_status` weight 0 by default. `original_configuration()`
  rebuilds the first version. See the module docstring.
- `play2vec.py`: `Play2VecDistance`, the learned-embedding baseline in the style
  of play2vec (Wang et al., KDD 2019). Situations are cut into 0.2 s segments,
  each segment becomes a token (k-means over player-order-free features:
  `play2vec_tokens.py`), tokens get skip-gram embeddings
  (`play2vec_skipgram.py`), and a denoising GRU encoder–decoder turns the token
  sequence into one play vector (`play2vec_sequence.py`, numpy with hand-written
  backpropagation). Distance = Euclidean distance between play vectors. Same team
  lookup and orientation requirement as `MultiAgentDistance`. It is *fitted*, so
  evaluation refits it per held-out match (`Play2VecFitter`, picklable, with segment
  features computed once by `precompute_features`). It has `distances_to`, so
  retrieval scores all candidates in one vectorised step. Defaults in
  `Play2VecConfig` are untuned. Differences from the paper are listed in the
  module docstring.
- `interaction_diagnostics.py`: read-only breakdown of an interaction-aware score
  into per-group contributions along its actual DTW path. Used by
  `scripts/diagnose_interaction.py`.

Both `MultiAgentDistance` and `InteractionAwareDistance` take `cache=True` to compute
each situation's features once, keyed by `(match_id, situation id)`. It is off by
default; use it only when that key identifies one fixed situation (as in an
evaluation run).

`banded_dtw.py`: scores one query against many candidates at once. Each distance
has `distances_to(query, candidates)`, equal to `[d(query, c) for c in candidates]`
exactly (same float64 arithmetic, tested for equality), but 10-50x faster: frame
costs are computed only inside the DTW band, and the recursion runs once per band
cell for all candidates together. `base.BatchDistanceFunction` describes the method;
`BruteForceRetriever` uses it when a distance has it.
