# evaluation

The predictive-validity pilot (P4-a, step 4): does the outcome distribution of a
situation's retrieved precedents forecast what actually happens next better than the
global base rate, and better than ball-only retrieval? Targets and protocol are
recorded in `docs/decisions.md` (D6).

- `protocol.py`: leave-one-match-out evaluation. `cross_match_rankings` ranks each
  situation's nearest situations from *other* matches under one distance;
  `precedent_forecasts` and `base_rate_forecasts` turn those rankings and the labels
  into one forecast per query. A query's own match never informs its forecast;
  `held_out_base_rate` is a target's base rate without one match.
  `per_fold_rankings` does the same for a distance learned from data (the play2vec
  baseline): it refits the distance once per held-out match, on the other matches only.
  `workers=n` runs folds in `n` processes, with identical results.

`forecasting/` is the maths of a forecast and its score, with no other project imports:

- `prediction.py`: the forecasts. The base rate is add-one-smoothed class frequencies
  of the training matches. A precedent forecast is the k neighbours' outcome
  frequencies, shrunk toward that base rate by `prior_strength` pseudo-observations.
- `scoring.py`: multi-class Brier score and log-loss (proper scoring rules),
  reliability-diagram bins, and a paired bootstrap for differences between methods.

A whole run is built from these, one module per step:

- `corpus.py`: `EvaluationCorpus`, every evaluable situation with its labels and
  possessing team, plus a count of the situations left out and why. `build_corpus`
  builds it from matches. `load_corpus` builds it from the prepared corpus
  (`stratalign prepare`). `without_dataset` drops one dataset's matches.
- `precedent_search/`: precedent search for one moment of a match, the interface shared
  by `stratalign search` and the live browser (`tools/live_browser`, P4-c, D19).
  - `live_match.py`: `LiveMatch(match).query_at(period, row)` cuts the possession in
    progress from its first frame to `row` (at most 5 s), oriented like the corpus
    situations, or says why there is nothing to search (no possession, under 1 s of it,
    ball not tracked). `LiveMatch.window(period, start_row, frames)` cuts the possession
    that starts at that row the same way, with the rest of it as the continuation, for
    `stratalign figure`.
  - `search.py`: `PrecedentSearch` indexes the evaluation corpus once per distance
    (`ball`, `multi_agent`, `interaction`; about 12 s for all four datasets) and
    `search(query)` returns, per distance, the k nearest situations from other matches by
    their first as many frames (`FeatureIndex.prefix`, exact) and the forecasts their
    labels give (`forecasting.prediction`, shrunk toward the other matches' base rate). A
    search of all three distances takes 8-20 ms. `EvaluationCorpus.start_rows` gives each
    situation's first row within its period, so a precedent can be found in its match.
  - `serialise.py`: `result_dict`, `query_dict` and `outcome_dict` turn the answer into
    JSON.
- `targets.py`: the three D6 targets (`next_action`, `possession_end`,
  `final_third`) as `Target`s.
- `methods.py`: `METHODS`, every retrieval method by name. `Method.rank` ranks a
  corpus, using `cross_match_rankings` for a fixed distance and `per_fold_rankings`
  for play2vec. `ABLATIONS` maps each interaction ablation to `interaction`.
  `RETRIEVERS` names how neighbours are found (`brute`, the default, or `cascade`);
  both give identical rankings.
- `report.py`: scores, the planned comparisons (against the base rate, against
  ball-only, and each ablation against the full interaction distance), the CSV files
  and the text tables.
- `run.py`: `EvaluationConfig`, every setting with D6's values as defaults.
  `evaluate` runs ranking, forecasting, scoring and comparing, and `write_result`
  writes the files. `runs_required` applies D8: with SoccerTrack in the corpus, the
  run is repeated without it.

Outcome labels come from `segmentation.outcomes`. Run it with `stratalign evaluate`
(see `src/cli/README.md`):

```bash
uv run stratalign evaluate --datasets metrica        # about 30 s
uv run stratalign evaluate                           # every dataset and method
```

Each evaluation gets a new timestamped folder, `outputs/evaluations/<YYYY-MM-DD_HH-MM-SS>/`
(`folders.new_evaluation_dir`), holding `scores.csv`, `comparisons.csv`, `calibration.png`
and `run.json` (the settings, the corpus, and the ranking time per method), the D8 rerun
in `without_soccertrack/`, and an `evaluation.json` describing the whole evaluation.

- `folders.py`: the evaluation folders and `evaluation.json`. It is written when the
  evaluation starts (status `running`) and again when it ends (`complete`, `failed` or
  `interrupted`). It records the start and end time, the command, the git commit and
  whether tracked files had uncommitted changes, package versions (numba among them),
  the datasets, every setting, and a summary of each run. The full field list is in the
  module docstring.

`benchmark/` is the speed benchmark (P4-b, D15, D17), kept apart from the accuracy
evaluation above:

`augmentation.py`: synthetic variants of real situations (mirror, time warp, player
permutation, jitter) and `augmented_corpus`, which yields the real situations then
seeded random variants up to a given size. **For speed benchmarks only, never for
quality claims (D15).** Variants keep their source's match and get ids containing `+aug`.

`speed.py`: `run_benchmark` builds a `FeatureIndex` at each corpus size (real
situations, then augmented ones) and times the same real queries, each excluding its own
match: build time, memory, latency (median, p95, max; bound and refine), pruning, and an
exhaustive-search check of a few queries per size. Latency is one query at a time, with
bounding on `config.threads` threads (default 1; the results are the same for any), and
`hardware_info` records the machine. Run it with `stratalign benchmark`.

Ranking is the expensive step (every situation against every other-match situation,
per method). `workers=n` spreads it over `n` processes with identical results, and
the distances' feature cache is on, so each situation's features are computed once
rather than per comparison. On this machine (M4 Max, 14 workers) the run on Metrica,
IDSSE and PFF ranked in roughly a quarter of an hour.
