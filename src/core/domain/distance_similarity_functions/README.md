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
- `named_configs/`: the named distances, `ball`, `multi_agent`, `interaction` and `end_state`, as
  configs, one file each (`NAMED_CONFIGS` holds them by name). `config_types.py` types a config
  (`DistanceConfig`, `DtwTime`, `EndStateTime`, `GroupConfig`, `FeatureSettings`), each type being
  the JSON object it describes. Every number is a named constant: the features' physical scales,
  `DEFAULT_WINDOW_FRAMES`, `STATE_FRAMES`, the weights and units in `settings.py`, and
  `end_state`'s fitted spreads and fills in `end_state_fit.py` (D55).
- `named_specs.py`: the named configs read into specs (`NAMED_SPECS`) by the same reader as a
  config file. `named_distance(name, teams)` builds one. A distance is data here, not a class:
  adding one means adding a config (D54). Why each is set as it is: `docs/methods/ball.md`,
  `multi_agent.md`, `interaction.md`, `end_state.md`.
- `composed.py`: the platform every hand-built distance runs on. A `DistanceSpec` says which
  feature groups a distance compares, with what weights, along a DTW path (`Dtw`) or as an end
  state (`EndState`), with what frame cost, scales and flag. `distance_from_spec` makes it a
  distance (`DtwDistance`, `FlaggedDtwDistance` or `StateDistance`, all `ComposedDistance`),
  which checks the tracking, computes and scales the features, and gives the per-pair
  reference (`__call__`), the batched `distances_to` and the lower bounds. `spec_with` changes a
  spec's settings (weights, band, end-state frames, scales, mirroring, the carrier settings).
  See `docs/methods/distance_specs.md`.
- `fitting.py`: `fit_state_scales`, an end state's scales (each feature's spread) and its carrier
  features' fill values, fitted to raw states from the corpus, as `end_state`'s were.
- `spec_mapping.py`: a spec as JSON-shaped data and back (`spec_to_mapping`,
  `spec_from_mapping`), the form of a distance config file (D53). Groups and features are named
  as in `features.FEATURE_GROUPS`.
- `checks.py`: the checks of a distance's settings (`check_window`, `check_last_frames`,
  `check_feature_frames`) and
  of the ball's tracking (`validated_ball`, `MissingBallObservationError`), and `last_rows`.
- `dtw/reference.py`: `dtw_from_cost_matrix`, DTW one table cell at a time, the reference the
  batched kernels are checked against, and `dtw_distance`, the ball distance computed pair by
  pair that way.
- `features/`: the features the distances are composed of, one per file in a folder per group
  (`features/{group}/{feature}.py`, 14 groups, 37 features). `base.Feature` is one number per
  frame with its scale, whether a reflection negates it and whether it can be undefined;
  `base.FeatureGroup` is the features a distance compares together. `frames.Frames` holds the
  steps several features share (observed players, outfield, centroids, the ball carrier,
  velocities), each computed once. The named distances list the groups they compare. Another 15 groups (39 features) hold the features `end_state` tried and left
  out (`docs/methods/end_state_development.md`, section 5), which no distance uses. See
  `docs/methods/features.md`.
- `play2vec/`: `Play2VecDistance` (`play2vec/model.py`), the learned-embedding baseline in the style
  of play2vec (Wang et al., KDD 2019). Situations are cut into 0.2 s segments,
  each segment becomes a token (k-means over player-order-free features:
  `play2vec/tokens.py`), tokens get skip-gram embeddings
  (`play2vec/skipgram.py`), and a denoising GRU encoder–decoder turns the token
  sequence into one play vector (`play2vec/sequence.py`, numpy with hand-written
  backpropagation). Distance = Euclidean distance between play vectors. Same team
  lookup and orientation requirement as `multi_agent`. It is *fitted*, so
  evaluation refits it per held-out match (`Play2VecFitter`, picklable, with segment
  features computed once by `precompute_features`). It has `distances_to`, so
  retrieval scores all candidates in one vectorised step. Defaults in
  `Play2VecConfig` are untuned. Differences from the paper are listed in
  `docs/methods/play2vec.md`.

`distance_from_spec` (and `named_distance`) take `cache=True` to compute each situation's features
once, keyed by `(match_id, situation id)`. It is off by default; use it only when that key
identifies one fixed situation (as in an evaluation run). They also take `last_frames`, which
replaces a DTW spec's own `Dtw.last_frames`: how many frames at the end of each situation it
compares (`stratalign evaluate --last-seconds`, D41). The features are computed from the whole
situation first, unless the spec sets `Dtw.feature_frames`: then the situation is cut to its last
`feature_frames` frames before any feature is computed, so that nothing earlier can change them
(D60). An end state's `EndState.frames` is how many of the last frames it averages.

`dtw/` is the compiled DTW engine every spec's distance runs on:

`dtw/banded.py`: scores one query against many candidates at once, compiled with
Numba. Each distance has `distances_to(query, candidates)`, equal to
`[d(query, c) for c in candidates]` exactly (same float64 operations in the same
order, tested for equality), but much faster than calling the distance per pair.
`grouped_cost_dtw` computes each frame cost from per-frame features (a list of
`CostTerm`s: RMS or Euclidean differences over feature columns, weighted) only inside
the DTW band, and runs the recursion in the same pass, for all of a batch's candidates
together. A spec's frame cost is a list of cost terms (`DistanceSpec.cost_terms`). `base.BatchDistanceFunction` describes the method;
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
