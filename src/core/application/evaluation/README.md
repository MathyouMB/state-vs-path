# evaluation

The predictive-validity pilot (P4-a, step 4): does the outcome distribution of a
situation's retrieved precedents forecast what actually happens next better than the
global base rate, and better than ball-only retrieval? Targets and protocol are
recorded in `docs/decisions.md` (D6). The situations, the targets and the forecasts come from
`situation_corpus`, which the live search (`precedent_search`) starts from too.

- `protocol.py`: leave-one-match-out evaluation. `cross_match_rankings` ranks each
  situation's nearest situations from *other* matches under one distance;
  `precedent_forecasts` and `base_rate_forecasts` turn those rankings and the labels
  into one forecast per query. A query's own match never informs its forecast.
  `per_fold_rankings` does the same for a distance learned from data (the play2vec
  baseline): it refits the distance once per held-out match, on the other matches only.
  `workers=n` runs folds in `n` processes, with identical results.
- `scoring.py`: multi-class Brier score and log-loss (proper scoring rules),
  reliability-diagram bins, and a paired bootstrap for differences between methods. It has no
  other project imports.

E4, the tactical feature ablation (D59, `experiments/e4/e4-no-a-correction/PROTOCOL.md`), adds four
modules:

- `feature_taxonomy.py`: `CATEGORIES` (the 29 feature groups in 8 tactical categories),
  `TEMPORAL_CLASSES` (instantaneous, current motion, historical summary) and the three
  `TEMPORAL_CONFIGURATIONS`: the current state, the history-augmented state (both the last
  frame only) and the full trajectory (all frames, DTW). `INSTANTANEOUS_STATE` is the corrected
  current state of D60 (`experiments/e4/e4-a-correction/PROTOCOL.md`): the instantaneous groups
  only, every feature computed from the final frame alone; `ALL_CONFIGURATIONS` holds all four.
- `ablation_configs.py`: `AblationConfig`, a feature composition compared one way, written as a
  standard weighted-RMS config; the E4a and E4b trials (standalone, additive, removal), the
  references and the E4d benchmark's entries; the correction's entries and planned comparisons
  (`correction_entries`, `correction_comparisons`).
- `ablation_scoring.py`: `corpus_feature_table` (every feature of every situation, once; or
  those of `FINAL_FRAME_GROUPS`, from each situation's final frame alone), `feature_differences`
  (the correction's audit: which final-frame values change with the frames before them),
  `base_rate_scores`,
  `score_config` (a config's per-situation scores at k = 20 on every target),
  `undefined_situations` (when a config is unsupported), the macro Brier skill
  (`selection_score`) and match-level intervals for differences between configs.
- `feature_selection.py`: `forward_selection`, greedy from ball-only, with the stopping rule
  fixed in the protocol.

`scoring.paired_match_bootstrap` resamples whole matches rather than single forecasts. Every
interval `svp evaluate` reports uses it (D63), as E4's do.

A whole run is built from these, one module per step:

- `methods.py`: `METHODS`, every retrieval method by name. Every fixed one is a distance spec
  (`NAMED_SPECS`, D52), and `spec_method` makes any spec a method, as for a config file passed to
  `svp evaluate --distance-specs` (`EvaluationConfig.distance_specs`, D53). `Method.rank` ranks a
  corpus, using `cross_match_rankings` for a fixed distance and `per_fold_rankings`
  for play2vec. `last_frames` makes a fixed distance compare only that many of each
  situation's last frames (`--last-seconds`, D41), and `band_frames` sets a DTW distance's band
  (`--band-seconds`, D48; 0 is frame by frame, without DTW). `ABLATIONS` maps each interaction
  ablation to `interaction`.
  `RETRIEVERS` names how neighbours are found (`brute`, the default, or `cascade`);
  both give identical rankings.
- `classifiers.py`: `CLASSIFIERS`, the non-retrieval baselines by name (so far
  `gradient_boosting`). `situation_features` summarises each situation's interaction-distance
  frame features into one vector; `classifier_forecasts` fits scikit-learn's
  `HistGradientBoostingClassifier` once per held-out match, on the other matches only,
  and forecasts that match's situations. The forecast does not depend on k, so the
  same scores appear at every k. Features and settings: `docs/methods/gradient_boosting.md`.
- `development_split.py`: `DEVELOPMENT_MATCHES` and `TEST_MATCHES`, the 37 and 36 matches of
  D39 without SoccerTrack's (D57), `EVALUATED_DATASETS`, the datasets `evaluate` reads by
  default (all but SoccerTrack), `half_split`, the rule that drew them (a test checks that it
  reproduces both lists), and `selected_matches`, which cuts a corpus to either (`--matches`).
- `report.py`: scores, the planned comparisons (against the base rate, against
  ball-only, each ablation against the full interaction distance, and each retrieval
  method against each classifier baseline) and the text tables.
- `run.py`: `EvaluationConfig`, every setting with D6's values as defaults.
  `evaluate` runs ranking, fits the classifiers, then forecasting, scoring and comparing, and
  returns an `EvaluationResult`. `runs_required` applies D8: with SoccerTrack in the corpus, the
  run is repeated without it.

Run it with `svp evaluate`
(see `src/adapters/driving/cli/README.md`):

```bash
uv run svp evaluate --datasets metrica        # about 30 s
uv run svp evaluate                           # every dataset and method
uv run svp evaluate --situation-seconds 3     # 3 s situations instead of 5 s (D40)
```

Nothing here reads or writes files. `run_records` keeps the results: the timestamped folders, their
record and the files in them.

`benchmark/` is the speed benchmark (P4-b, D15, D17), kept apart from the accuracy
evaluation above:

`augmentation.py`: synthetic variants of real situations (mirror, time warp, player
permutation, jitter) and `augmented_corpus`, which yields the real situations then
seeded random variants up to a given size. **For speed benchmarks only, never for
quality claims (D15).** Variants keep their source's match and get ids containing `+aug`.

`speed.py`: `run_benchmark` builds a `FeatureIndex` (or with `index="clustered"` a
`ClusteredFeatureIndex`, and with `index="signatures"` a `PrefixSignatureIndex`, D38; the
results are identical) at each corpus size (real
situations, then augmented ones) and times the same real queries, each excluding its own
match: build time, memory, latency (median, p95, max; bound and refine), pruning, and an
exhaustive-search check of a few queries per size. Latency is one query at a time, with
bounding on `config.threads` threads (default 1; the results are the same for any), and
`run_records` saves the machine with the results. Run it with `svp benchmark`.
With `config.prefix_frames` the queries are searched at each of those lengths instead
(`prefix_query`: a query's first frames), in the index's `prefix`, as the live search
searches a possession in progress; for `end_state` the index is then a `StateIndex`.
`load_query_pool` draws the queries from other prepared matches instead, such as Google
Research Football games, which are only ever queries, never indexed (D35). There is one
row of results per size and query length (`frames`). With `config.growing` as well, each
query is followed a frame at a time from the first of those lengths to the last by a
`GrowingSearch`, which updates its answer instead of searching again (`GrowingQueries`,
D37): each length's row times the updates that reach it (the first length's, the search's
start), and every update is kept in `updates.csv`.

Ranking is the expensive step (every situation against every other-match situation,
per method). `workers=n` spreads it over `n` processes with identical results, and
the distances' feature cache is on, so each situation's features are computed once
rather than per comparison. On this machine (M4 Max, 14 workers) the run on Metrica,
IDSSE and PFF ranked in roughly a quarter of an hour.
