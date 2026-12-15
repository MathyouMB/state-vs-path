# distance_similarity_functions

Ways to measure how similar two soccer situations are (lower distance = more
similar). Each one implements `DistanceFunction` from `base.py`, so they can be
swapped and compared.

- `base.py`: the `DistanceFunction` interface
- `mirror.py`: left-right mirror invariance (D29). Every distance compares the
  query and its mirror image (y -> -y) with each candidate and keeps the smaller value,
  so a mirrored copy is at distance zero. Each DTW distance names the feature columns a
  reflection negates (`mirror_columns`); `mirror_invariant=False` gives the distance
  without it. See `docs/methods/mirror_invariance.md`.
- `composed.py`: the platform every hand-built distance runs on. A `DistanceSpec` says which
  feature groups a distance compares, with what weights, along a DTW path (`Dtw`) or as an end
  state (`EndState`), with what frame cost, scales and flag. `distance_from_spec` makes it a
  distance (`DtwDistance`, `FlaggedDtwDistance` or `StateDistance`, all `ComposedDistance`),
  which checks the tracking, computes and scales the features, and gives the per-pair
  reference (`__call__`), the batched `distances_to` and the lower bounds. `ball_dtw`,
  `multi_agent`, `interaction` and `end_state` are specs on it (`ball_spec`, …), and their
  classes only build the spec from their arguments. See `docs/methods/distance_specs.md`.
- `spec_mapping.py`: a spec as JSON-shaped data and back (`spec_to_mapping`,
  `spec_from_mapping`), the form of a distance config file (D53). Groups and features are named
  as in `features.FEATURE_GROUPS`.
- `checks.py`: the checks of a distance's settings (`check_window`, `check_last_frames`) and
  of the ball's tracking (`validated_ball`, `MissingBallObservationError`), and `last_rows`.
- `dtw/reference.py`: `dtw_from_cost_matrix`, DTW one table cell at a time, the reference the
  batched kernels are checked against.
- `features/`: the features the distances are composed of, one per file in a folder per group
  (`features/{group}/{feature}.py`, 14 groups, 37 features). `base.Feature` is one number per
  frame with its scale, whether a reflection negates it and whether it can be undefined;
  `base.FeatureGroup` is the features a distance compares together. `frames.Frames` holds the
  steps several features share (observed players, outfield, centroids, the ball carrier,
  velocities), each computed once. `multi_agent`, `interaction` and `end_state` list the groups
  they compare. Another 15 groups (39 features) hold the features `end_state` tried and left
  out (`docs/methods/end_state_development.md`, section 5), which no distance uses. See
  `docs/methods/features.md`.
- `ball_dtw.py`: `BallDTWDistance`, DTW over ball x/y with a Sakoe–Chiba
  window (default 10 frames). Score = cumulative cost / length, i.e. mean
  metres per frame. Rejects missing ball positions.
- `multi_agent.py`: `MultiAgentDistance`, one DTW over ball + team shape
  (centroids, compactness, width/depth, defensive line) for attackers and
  defenders. Needs a `(match_id, situation_id) -> team` lookup for the team in
  possession, and situations oriented first (`pitch_orientation`) so that team
  attacks +x. Unitless score; see `docs/methods/multi_agent.md`.
- `interaction.py`: `InteractionAwareDistance`, the multi-agent features plus
  ball-carrier interactions (pressure, teammate support, closing speed) in one
  DTW. Same team lookup and orientation requirement; frames with no confident
  carrier are marked unassigned, never zero-filled. Local scales (10 m, 20 m,
  10 m/s); `carrier_status` weight 0 by default. See `docs/methods/interaction.md`.
- `end_state.py`: `EndStateDistance`, no DTW: each situation becomes one vector of 37
  features of the ball, both teams and the ball carrier in the last 0.2 s (`state_frames`) of the window
  (positions, velocities, goal geometry, players around the ball, pressure and support),
  each divided by its spread over the corpus (`fit_scales` recomputes the spreads), and the
  distance is the Euclidean distance between the two vectors. Same team lookup, orientation and completeness rules as
  `MultiAgentDistance`; `cache=True` as for it. It is a `GroupedCostDistance` of one frame
  (the end state) with no warping band and one `norm` cost term, so `distances_to`, the
  feature index and the speed benchmark use the same kernel as the DTW distances. It has
  no `lower_bounds_to`. `state_trajectory` gives its state after every frame of a
  situation (`base.StateTrajectoryDistance`), which the live search's `StateIndex` stores.
  See `docs/methods/end_state.md`.
- `play2vec/`: `Play2VecDistance` (`play2vec/model.py`), the learned-embedding baseline in the style
  of play2vec (Wang et al., KDD 2019). Situations are cut into 0.2 s segments,
  each segment becomes a token (k-means over player-order-free features:
  `play2vec/tokens.py`), tokens get skip-gram embeddings
  (`play2vec/skipgram.py`), and a denoising GRU encoder–decoder turns the token
  sequence into one play vector (`play2vec/sequence.py`, numpy with hand-written
  backpropagation). Distance = Euclidean distance between play vectors. Same team
  lookup and orientation requirement as `MultiAgentDistance`. It is *fitted*, so
  evaluation refits it per held-out match (`Play2VecFitter`, picklable, with segment
  features computed once by `precompute_features`). It has `distances_to`, so
  retrieval scores all candidates in one vectorised step. Defaults in
  `Play2VecConfig` are untuned. Differences from the paper are listed in
  `docs/methods/play2vec.md`.

Both `MultiAgentDistance` and `InteractionAwareDistance` take `cache=True` to compute
each situation's features once, keyed by `(match_id, situation id)`. It is off by
default; use it only when that key identifies one fixed situation (as in an
evaluation run).

`BallDTWDistance`, `MultiAgentDistance` and `InteractionAwareDistance` take `last_frames` to
compare only that many frames at the end of each situation (default: all of them). The
features are computed from the whole situation first. `EndStateDistance`'s `state_frames`
is the number of last frames it averages (`stratalign evaluate --last-seconds`, D41).

`dtw/` is the compiled DTW engine the three hand-built distances share:

`dtw/banded.py`: scores one query against many candidates at once, compiled with
Numba. Each distance has `distances_to(query, candidates)`, equal to
`[d(query, c) for c in candidates]` exactly (same float64 operations in the same
order, tested for equality), but much faster than calling the distance per pair.
`grouped_cost_dtw` computes each frame cost from per-frame features (a list of
`CostTerm`s: RMS or Euclidean differences over feature columns, weighted) only inside
the DTW band, and runs the recursion in the same pass, for all of a batch's candidates
together. `ball`, `multi_agent` and `interaction` describe their frame costs as cost
terms and call it. `base.BatchDistanceFunction` describes the method;
`BruteForceRetriever` uses it when a distance has it. The compiled code is cached on
disk, so only the first run on a machine compiles it (a few seconds).

`dtw/lower_bounds.py`: `grouped_cost_lower_bounds` bounds `grouped_cost_dtw` from below
(LB_Keogh generalised to weighted groups of features: each candidate frame's distance to
the min/max envelope of the query frames it can be aligned with). `ball` and
`multi_agent` expose it as `lower_bounds_to(query, candidates)`
(`base.LowerBoundedDistance`); retrievers use it to skip candidates that cannot be among
the nearest. The bound is exact in floating point up to a 1e-9 relative safety margin, and is
tested never to exceed the distance.

`dtw/weighted_mean_bounds.py`: `variable_weight_lower_bounds` does the same for frame costs
whose terms switch on and off, as the interaction distance's do: an interaction group
counts only where both frames define it, and the carrier-flag term adds its weight when
flags differ. The frame cost is a weighted mean over the active terms, so the bound takes
each term's envelope-gap bound and the smallest weighted mean over every set of terms
that could be active (optional terms added in increasing order while below the mean).
`interaction` exposes it as `lower_bounds_to`. On the full corpus it prunes about 91% of
candidates (82% with the carrier term on), against 96% for `multi_agent`: undefined
frames make it looser. Like `lower_bounds`, it takes `threads` (identical results for any
count); it costs about 6 us per candidate on one thread, roughly 7x the plain bound, and
`rows=` bounds only some candidates. `always_active_lower_bounds` is a cheaper, looser
bound on the same distance (the always-active terms' bound, scaled by their share of the
largest possible weight), computed by the fast kernel; an index uses it first.
`banded.grouped_cost_dtw` also takes `threads` (identical scores for any count).

`dtw/growing.py`: `grow_tables` extends DTW tables as the query and the candidates gain
frames together, for a search that follows a possession as it grows
(`nearest_neighbor_retrieval_algorithms.growing_search`, D37). A table of m frames is the
top-left corner of the table of m + 1, so it keeps only each table's last row and column of
the band (`TableEdges`, `2 * window + 1` cells) and adds the new ones. It uses `banded`'s
frame cost and recursion (`frame_costs`, `min3`), so a grown distance equals
`grouped_cost_dtw` of the two prefixes exactly, which the tests check at every length.

`dtw/threads.py`: `max_threads` and `check_threads`, the thread limit every compiled
kernel shares (used by the retrievers and the CLI as well).

`base.GroupedCostDistance` (`frame_features`, `cost_terms` and `mirror_columns`,
implemented by `ball`, `multi_agent`, `interaction` and `end_state`) describes a distance as
`grouped_cost_dtw` over per-frame features, taken for the query and its mirror image, so
an index (`nearest_neighbor_retrieval_algorithms.feature_index`) can compute every
situation's features once. `base.FlaggedGroupedCostDistance` adds a
per-frame flag compared by the cost (`frame_features_and_flags` and `flag_weight`):
`interaction`'s ball-carrier status.
