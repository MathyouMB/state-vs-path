# evaluation

The predictive-validity pilot (P4-a, step 4): does the outcome distribution of a
situation's retrieved precedents forecast what actually happens next better than the
global base rate, and better than ball-only retrieval? Targets and protocol are
recorded in `docs/decisions.md` (D6).

- `protocol.py`: leave-one-match-out evaluation. `cross_match_rankings` ranks each
  situation's nearest situations from *other* matches under one distance;
  `precedent_forecasts` and `base_rate_forecasts` turn those rankings and the labels
  into one forecast per query. A query's own match never informs its forecast.
  `per_fold_rankings` does the same for a distance learned from data (the play2vec
  baseline): it refits the distance once per held-out match, on the other matches only.
  `workers=n` runs folds in `n` processes, with identical results.
- `prediction.py`: the forecasts. The base rate is add-one-smoothed class frequencies
  of the training matches. A precedent forecast is the k neighbours' outcome
  frequencies, shrunk toward that base rate by `prior_strength` pseudo-observations.
- `scoring.py`: multi-class Brier score and log-loss (proper scoring rules),
  reliability-diagram bins, and a paired bootstrap for differences between methods.

Outcome labels come from `segmentation.outcomes`. To run the pilot on Metrica, or on
every loadable match of the three datasets:

```bash
uv run python -B scripts/evaluate_retrieval.py
uv run python -B scripts/evaluate_retrieval.py --datasets metrica idsse pff --workers 14
```

This writes `outputs/evaluation/scores.csv`, `comparisons.csv` and `calibration.png`.

Ranking is the expensive step (every situation against every other-match situation,
per distance). `cross_match_rankings(..., workers=n)` spreads queries over `n`
processes with identical results, and the script turns on the distances' feature
cache, so each situation's features are computed once rather than per comparison.

The prepared corpus (situations, labels, teams) is cached in `outputs/evaluation_cache/`
as `.npz` + `.json`, keyed on the datasets, every raw file's size and modification
time, and the project's source code; `--no-corpus-cache` rebuilds it. On this machine
(M4 Max, 14 workers) the three-dataset run ranks in roughly a quarter of an hour.
