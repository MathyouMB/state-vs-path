# E1. Representation comparison

**RQ1: does adding team shape improve predictive validity over ball-only similarity?**

Each situation is the first 5 s of a possession. For every situation we retrieve its k nearest
situations from *other* matches (leave one match out). Their outcomes make a forecast, and we
score that forecast against what actually happened, using the Brier score and log-loss (lower is
better). The protocol is D6 in [`docs/decisions.md`](../../docs/decisions.md). This folder layout
is D58.

## What is compared

| Method | What it compares | Config |
|---|---|---|
| `base_rate` | nothing: always forecasts the outcome frequencies of the other matches | (built in) |
| `play2vec` | learned play embeddings, refitted for each held-out match ([`docs/methods/play2vec.md`](../../docs/methods/play2vec.md)) | (built in) |
| `ball` (ball-only) | `ball_position`: `ball_x`, `ball_y` | [`configs/ball.json`](configs/ball.json) |
| `ball_team_shape` | `ball_position`: `ball_x`, `ball_y`<br>`team_centroids`: `att_centroid_x`, `att_centroid_y`, `def_centroid_x`, `def_centroid_y`<br>`team_compactness`: `att_compactness`, `def_compactness`<br>`team_extent`: `att_width`, `def_width`, `att_depth`, `def_depth` | [`configs/ball_team_shape.json`](configs/ball_team_shape.json) |

- **The same for every method:** DTW with a band of 10 frames (0.4 s), 5 s situations, k = 20 (with
  5, 10 and 40 as a sensitivity check), a prior strength of 1, and 2,000 paired-bootstrap resamples of whole matches (D63)
  with seed 0.
- **The data:** the 73 matches of D57 (Metrica 2, IDSSE 7, PFF 64), giving 7,415 situations.
- **Classifier baselines:** none.
- **`ball`:** this is the built-in method. `configs/ball.json` is its config, exactly as
  `svp spec ball` prints it, and a config gives the same results as the built-in method
  (D53).
- **`ball_team_shape`:** this is `multi_agent` without its `defensive_line` group. It keeps
  `multi_agent`'s frame cost (`weighted_rms`) and physical scales: 105 m for lengths, 68 m for
  widths, and 62.5 m for compactness, which is half the pitch diagonal.
- **Frame cost:** the two distances score each frame differently. `ball` uses the plain Euclidean
  distance in metres, as StratAlign 1.0 did. With a single group, that changes only how x is
  weighted against y.

## Reproduce

From the repository root, on the commit that added this folder:

```bash
# 1. A fresh prepared corpus of the 73 matches (about 48 min on an M4 Max)
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus

# 2. Check that the ball-only config is the built-in ball method's config
uv run svp spec ball | diff - experiments/e1/configs/ball.json

# 3. The evaluation (about 15 min with 14 workers)
uv run svp evaluate --corpus outputs/experiments/corpus \
  --methods ball play2vec \
  --distance-specs experiments/e1/configs/ball_team_shape.json \
  --classifiers \
  --matches all --situation-seconds 5 \
  --workers 14 \
  --name e1-representation \
  --output-dir experiments/e1/results
```

- **What makes a result:** `--workers` only changes how fast the run goes, not its results.
- **`--classifiers`:** given with no names, it leaves out the gradient-boosting baseline.
- **Your output folder:** to keep the committed results, pass a different `--output-dir`.
- **Run used here:** the corpus was prepared at `/Users/matthew/p4a/outputs/experiments/corpus`.
  The evaluation was first run on code `928e8d2` (master `d2edb4c` plus this folder's configs). It
  was run again on `907e68b`, when the intervals changed to resample whole matches (D63); these
  are that run's results. The scores are identical in both runs, and only the intervals differ.
- **Why `dirty: true` in `evaluation.json`:** the run writes its results into this folder, which
  git tracks. No code was changed.

## Files

- `configs/`: the two distance configs.
- `prepare.log`: the output of step 1.
- `results.log`: the output of step 3.
- `results/`:
  - `evaluation.json`: the command, the commit, the package versions and the settings.
  - `run.json`: the corpus and what was left out of it.
  - `scores.csv`: every method, target and k.
  - `comparisons.csv`: the paired-bootstrap differences, resampling whole matches.
  - `calibration.png`: the reliability diagrams.

## Results

The scores are at k = 20. Lower is better, and the best retrieval method for each target is in
bold.

| Target (n) | Metric | base rate | play2vec | ball | ball + team shape |
|---|---|---|---|---|---|
| next_action (7,415) | Brier | 0.413 | 0.399 | **0.385** | **0.385** |
| | log-loss | 0.737 | 0.745 | **0.718** | 0.723 |
| possession_end (7,380) | Brier | 0.524 | 0.532 | **0.525** | **0.525** |
| | log-loss | 0.991 | 1.054 | 1.049 | **1.044** |
| final_third (7,414) | Brier | 0.499 | 0.394 | **0.367** | 0.377 |
| | log-loss | 0.692 | 0.575 | **0.538** | 0.551 |

### Ball + team shape against ball only

The values are differences, `ball_team_shape − ball`, with their 95% paired-bootstrap intervals over matches.
A negative difference means team shape helps.

| Target | Brier diff | log-loss diff |
|---|---|---|
| next_action | +0.0001 [−0.0042, +0.0049] | +0.0043 [−0.0107, +0.0211] |
| possession_end | +0.0001 [−0.0048, +0.0048] | −0.0050 [−0.0235, +0.0128] |
| final_third | **+0.0096 [+0.0037, +0.0156]** worse | **+0.0135 [+0.0060, +0.0213]** worse |

All other comparisons, including those against the base rate, are in
[`results/comparisons.csv`](results/comparisons.csv).

### Intervals over matches (D63)

The intervals resample whole matches, because situations from one match are not independent.
They were first computed by resampling single situations. The change widens them only slightly,
and one verdict changes. Ball + team shape's log-loss gain over the base rate on `next_action`,
−0.0141, is no longer clear: [−0.0310, +0.0035], where it was [−0.0283, −0.0004]. Every comparison
in the tables above keeps its verdict.

## What it shows

1. **Team shape does not improve on ball-only similarity.**
   - On `next_action` and `possession_end`, the difference is indistinguishable from zero on both
     metrics.
   - On `final_third`, it is clearly worse.
   - So on this corpus the answer to RQ1 is no, for this way of adding team shape: these 12
     features, weighted equally, compared frame by frame along a DTW path.
2. **Ball-only retrieval and ball + team shape both beat the base rate.**
   - On `final_third` the gain is large: Brier −0.132 for ball and −0.122 for ball + team shape.
   - On `next_action` the gain is smaller: Brier −0.028 for both.
   - On `possession_end` they do not beat it. Their Brier is level with the base rate's, and their
     log-loss is worse, by +0.058 for ball and +0.053 for ball + team shape.
3. **play2vec is worse than ball-only retrieval on every target and both metrics.**
   - The one exception is `possession_end` log-loss, where the difference is not clear.
   - Its log-loss is no better than the base rate's on `next_action` and worse on
     `possession_end`.
4. **The other values of k (5, 10 and 40) tell the same story** (`scores.csv`).
   - play2vec is behind ball-only retrieval at every k.
   - Ball + team shape is never clearly ahead of ball only. On `possession_end` the two trade
     places as k changes, and they never differ by more than 0.006 in Brier.

## Sanity check

The ball and play2vec scores match, to every printed digit, the runs of
`outputs/evaluations/2026-12-15_02-49-24_grid-full-dtw-83` and
`2026-12-15_08-10-03_grid-play2vec-83`. Those runs used the older 83-match corpus, and we compare
their `without_soccertrack` part. The fresh corpus therefore reproduces the old one on these 73
matches.
