# End-state distance

Code: `src/core/domain/distance_similarity_functions/end_state.py` (`EndStateDistance`). Evaluation
method: `end_state`.

Two situations are compared by how they *end*: where the ball and both teams are, how they
are moving and what the ball carrier faces, in the last 0.2 s of the window. Each situation
becomes one vector of 37 features. The distance is the Euclidean distance between the two
vectors, after each feature is divided by its spread over the corpus.

## Why the end of the window

The outcomes we forecast (D6) are decided *after* the window: the next action, how the
possession ends, whether the ball reaches the final third. The state just before that
point is what they depend on most. The other distances compare the whole 5 s path under
DTW, which gives the first second as much weight as the last. On the 26 development matches
of the design (below), matching only the last frames already did better than any DTW
distance:

| distance (development matches, k = 20) | mean Brier gain over the base rate |
|---|---|
| `interaction` (DTW, 5 s) | +0.047 |
| `multi_agent` (DTW, 5 s) | +0.048 |
| `ball` (DTW, 5 s) | +0.050 |
| the 13 `multi_agent` features, every 5th frame, no DTW | +0.049 |
| the 13 `multi_agent` features, last frame only | +0.061 |
| the 13 `multi_agent` features, weighted by recency (time constant 0.5 s) | +0.059 |
| **`end_state`** | **+0.069** |

"Mean Brier gain" is the base rate's Brier score minus the method's, averaged over the three
targets; higher is better.

## Features

Every feature is averaged over the last `state_frames` frames, by default `STATE_FRAMES` = 5
(0.2 s). `stratalign evaluate --last-seconds end_state=1` sets another length (D41); the scales below
stay the ones fitted at 0.2 s. Positions are in
canonical coordinates (the team in possession attacks +x, centre origin); the attacking
goal is at x = 52.5 m. Velocities are backward differences over `VELOCITY_LAG_FRAMES` = 5
frames (0.2 s, the interaction distance's lag), so the distance needs at least 10 frames
by default (`min_frames`).
Goalkeepers count as players everywhere except in the multi-agent shape features, which use
outfield players (`docs/methods/multi_agent.md`).

| Group | Features | Scale |
|---|---|---|
| ball | `ball_x`, `ball_y` | 23, 19 m |
| | `ball_velocity_x`, `ball_velocity_y`, `ball_speed` | 5.5, 6.3, 5.1 m/s |
| | `goal_distance`: ball to the centre of the goal | 21 m |
| | `goal_angle`: angle between the ball-to-goal line and the pitch's long axis (0 = straight on) | 0.28 rad |
| | `touchline_distance`: ball to the nearer touchline | 9.7 m |
| team shape | the 11 `multi_agent` team features (centroids, compactness, width, depth, deepest outfield defender) | 2.4-17 m |
| | `att_most_advanced_x`: the most advanced attacker | 15 m |
| team motion | `att_centroid_velocity_x/y`, `def_centroid_velocity_x/y` (outfield centroids) | 1.2-1.9 m/s |
| around the ball | `nearest_defender_distance`, `nearest_attacker_distance` | 5.6, 4.1 m |
| | `defenders_within_5m`, `defenders_within_10m`, `attackers_within_10m` | 0.72, 1.4, 0.98 |
| | `defenders_goal_side`, `attackers_ahead_of_ball`: players with x beyond the ball's | 2.8, 3.0 |
| | `defenders_in_shooting_cone`: defenders inside the angle between the posts, seen from the ball | 0.82 |
| ball carrier | `pressure`, `support_nearest`, `support_mean3`, `closing_speed` (`docs/methods/interaction.md`) | 5.1, 4.3, 4.3 m, 1.9 m/s |
| | `carrier_assigned`: share of the last frames with a carrier within 2 m of the ball | 0.48 |

The exact scales are in `FEATURES`.

**Scales.** Each scale is the feature's standard deviation over the situations of the
evaluation corpus (all 83 matches, 9,088 situations; for the carrier features, the situations
where they are defined), rounded to two significant figures. This uses no outcome labels.
Dividing by the standard deviation gives every feature the same spread, so the Euclidean
distance counts each feature equally. Equal weights were not a starting guess left untested:
learned weights gained nothing (below). `fit_scales` computes the scales and the
undefined-carrier values below from raw end states:

```python
corpus = load_corpus(Path("outputs/corpus"), ["metrica", "idsse", "pff", "soccertrack"])
raw = np.array(
    [end_state_features(s.tracking, corpus.teams[situation_key(s)]) for s in corpus.situations]
)
scales, undefined_values = fit_scales(raw)
```

**Refitted on 83 matches (D36).** Until 2026-12-01 the scales were fitted on the first 50
matches (5,831 situations), and every result in this note was measured on those matches with
those scales, except the 83-match evaluation ("The official evaluation", below). Refitting on
all 83 changed 15 of the 37 rounded scales, most by 3% or less.
The largest changes are `nearest_attacker_distance` (3.5 to 4.1 m), `closing_speed` (2.1 to
1.9 m/s) and `nearest_defender_distance` (5.2 to 5.6 m). The undefined values of pressure
and closing speed became 7.5 m and 1.1 m/s. On the 83 matches, 95.9% of each situation's 20
nearest neighbours from other matches are the same under both sets of scales.

**Fitted on fewer matches.** How much the scales move when fitted on a subset of the 83
matches (2026-12-11, commit 2dacca6, `fit_scales` on the subset's raw end states). "Shift" is
a feature's unrounded standard deviation on the subset against the one on all 83. "Overlap"
is the share of each situation's 20 nearest neighbours from other matches, over all 83
matches with mirroring, that stay the same as under `FEATURES`. No outcome labels and no
forecasts are involved; Brier scores were not measured.

| fitted on | situations | median feature shift | largest shift | rounded scales changed | overlap at k = 20 |
|---|---|---|---|---|---|
| the 41 test matches (D39) | 4,581 | 0.7% | `nearest_attacker_distance` -5% | 16 of 37 | 97.6% |
| the 42 development matches | 4,507 | 0.7% | `nearest_attacker_distance` +5% | 18 of 37 | 98.0% |
| the first 24 test matches | 2,856 | 1.2% | `nearest_attacker_distance` -21%, `nearest_defender_distance` -14% | 16 of 37 | 94.6% |

On random draws of n matches (numpy `default_rng(0)`; 300 draws for the shifts, 5 for the
overlap):

| n | median feature shift | largest feature shift, median / 95th percentile | overlap at k = 20 |
|---|---|---|---|
| 5 | 3.3% | 29% / 78% | 90.6% |
| 10 | 2.3% | 27% / 47% | 93.2% |
| 20 | 1.5% | 22% / 32% | 94.9% |
| 41 | 0.8% | 9% / 26% | 96.3% |
| 60 | 0.5% | 6% / 16% | 97.5% |

- From about 20 matches, a typical scale moves by 1-2%. About half the rounded scales still
  change, because a 1% move often crosses a two-significant-figure boundary, but the
  neighbours barely do.
- The large shifts are almost all one feature: `nearest_attacker_distance` is the most
  shifted in 247 of 300 draws of 20 matches (`closing_speed` in 30). Its spread comes from a
  PFF-only tail: the largest value is 76 m in PFF and at most 28 m in the other datasets, and
  dropping the top 0.5% of values over the corpus lowers its standard deviation from 4.1 to
  3.1 m. Whether a subset holds those few situations decides its scale. A robust spread (the
  interquartile range, say) for this feature would remove most of the shift; not tried.
- Fitting on all 83, test matches included, is not a leak: the scales use no labels.

**Undefined carrier features.** In a frame with no carrier, pressure, support and closing
speed are undefined (`interaction.md`). Each is averaged over the frames where it is
defined. If no carrier is assigned in any of the last 5 frames (48% of situations), each takes
its mean over the corpus (`UNDEFINED_VALUES`), which adds no difference against a typical
situation, and `carrier_assigned` = 0 records that no one was on the ball. Filling with
one standard deviation either side of the mean instead did no better.

**Mirror invariance (D29).** A reflection y -> -y negates the six y features (`ball_y`,
`ball_velocity_y` and the four centroid and centroid-velocity y features). Every other
feature is a distance, a count, an x coordinate or an angle measured from the long axis, which
the reflection leaves unchanged. Like the DTW distances, the distance compares the query and
its negated copy with each candidate and keeps the smaller value (`mirror.md`). A mirrored
copy is therefore at distance 0, which a test checks along with the per-column agreement
between mirrored tracking and negated features.

**Player order.** Every feature is computed from a team's set of players, so player order
and slot identity don't matter (tested).

**Completeness.** As for `multi_agent`: the ball in every frame, every player slot seen in
every frame or none, and at least 7 players per team. Missing values raise; nothing is
interpolated. The evaluation corpus already guarantees this (`situation_corpus`).

## How it was developed (D6: no tuning on test matches)

The features and every setting were chosen on 26 **development** matches, half of each
dataset's, drawn at random. The other 24 **test** matches were scored once, with the
final design. These were the 50 matches before D36. Of the 33 PFF matches it added, 16
joined the development matches and 17 the test matches, drawn by the same rule (D39), so
there are now 42 and 41, about half of each dataset's again; the design did not change. The
full log, with every experiment, the negative results, the match lists and the checks, is
[end_state_development.md](end_state_development.md).

**The 41 test matches (D39).** `stratalign evaluate`'s protocol within the test matches,
every method: a test match's precedents, base rate and classifier training come from the
other 40 only. Record `2026-12-01_16-59-47_end-state-test-41` (commit a5f2f29, clean
checkout; the corpus restricted to the 41 by a script around the evaluate command, as its
recorded command says). k = 20, Brier / log-loss:

| method (leave one match out within the 41 test matches, k = 20) | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3673 / 0.674 | 0.5092 / 0.964 | 0.5007 / 0.694 | |
| `play2vec` | 0.3608 / 0.703 | 0.5213 / 1.057 | 0.4016 / 0.584 | +0.031 |
| `gradient_boosting` | 0.3536 / 0.829 | 0.5363 / 1.136 | 0.3630 / 0.527 | +0.041 |
| `interaction` | 0.3428 / 0.651 | 0.5142 / 1.036 | 0.3840 / 0.560 | +0.045 |
| `multi_agent` | 0.3431 / 0.663 | 0.5132 / 1.030 | 0.3818 / 0.558 | +0.046 |
| `ball` | 0.3423 / 0.660 | 0.5133 / 1.036 | 0.3759 / 0.550 | +0.049 |
| **`end_state`** | **0.3271 / 0.622** | **0.4983 / 1.002** | **0.3593 / 0.529** | **+0.064** |

Paired differences in Brier score (95% bootstrap intervals):

| `end_state` against | next action | possession end | final third |
|---|---|---|---|
| base rate | -0.040 (-0.047, -0.032) | -0.011 (-0.017, -0.004) | -0.141 (-0.152, -0.130) |
| `ball` | -0.015 (-0.021, -0.009) | -0.015 (-0.021, -0.009) | -0.017 (-0.024, -0.009) |
| `gradient_boosting` | -0.026 (-0.035, -0.018) | -0.038 (-0.047, -0.029) | -0.004 (-0.012, +0.006) |

On the test matches `end_state` beats `ball` on every target, in Brier score and in
log-loss, and by as much as on the first 24 (below): 0.016 in mean Brier gain both times.
Without SoccerTrack (36 matches) its mean gain is +0.065, against `ball` +0.046, and it still
beats `ball` on every target. Gradient boosting does much worse here than over all 83
matches (+0.041 against +0.068): each fold trains on 40 matches here and 82 there, and it is
the method that gained most from more matches ("The official evaluation", below). So
`end_state` is better than it here on next action and possession end, and level on final
third, but at half the training data, which costs gradient boosting more than the retrieval
methods.

**The 24 test matches, scored once at the end of the design** (the development harness,
`end_state_development.md`, section 9; scales fitted on the 50 matches):

| distance (leave one match out within the test matches, k = 20) | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3572 | 0.5041 | 0.5008 | |
| `interaction` | 0.3336 | 0.5080 | 0.3834 | +0.046 |
| `multi_agent` | 0.3371 | 0.5067 | 0.3786 | +0.047 |
| `ball` | 0.3350 | 0.5075 | 0.3687 | +0.050 |
| **`end_state`** | **0.3195** | **0.4889** | **0.3542** | **+0.067** |

On those 24 `end_state` minus `ball` is -0.016 in mean Brier score (95% interval -0.022 to
-0.011, bootstrap over matches), and log-loss is lower on all three targets.

`stratalign evaluate` reports leave one match out over all 83 matches, so the 26 development
matches the design was chosen on are queries there too, which flatters `end_state` a little.
Read the test-match figures as the clean estimate.

In short, from the log:

- **Every feature group helps, and nothing more does.** Removing any group made forecasts
  worse (team motion and the carrier features most). Every one of 16 further groups tried,
  among them space control, passing lanes and longer-term velocities, made them worse or
  changed nothing.
- **Equal weights are right.** Weights learned on the forecast loss came out close to equal
  and gained nothing. Whitening the correlated features made things worse.
- **A supervised distance gains nothing.** Comparing situations by a classifier's predicted
  outcomes did no better. With k = 20, the noise of averaging 20 outcomes caps every distance.
- **It does not recognise datasets.** Its share of same-dataset neighbours matches the DTW
  distances' and each dataset's share of the corpus, and it beats `ball` on every dataset,
  at every k, and without SoccerTrack.

## The official evaluation (all 83 matches)

`stratalign evaluate`, every method, D16 record `2026-12-01_14-50-59_corpus-83` (commit
a5f2f29, clean checkout, 1 h 47 min on 14 workers; `--retriever cascade`, whose rankings
equal brute force's). k = 20, Brier / log-loss:

| method | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3746 / 0.683 | 0.5106 / 0.965 | 0.5002 / 0.693 | |
| `play2vec` | 0.3640 / 0.690 | 0.5173 / 1.033 | 0.3887 / 0.571 | +0.038 |
| `interaction` | 0.3506 / 0.658 | 0.5130 / 1.025 | 0.3730 / 0.548 | +0.050 |
| `multi_agent` | 0.3478 / 0.657 | 0.5126 / 1.033 | 0.3689 / 0.542 | +0.052 |
| `ball` | 0.3495 / 0.664 | 0.5083 / 1.020 | 0.3639 / 0.533 | +0.055 |
| `gradient_boosting` | 0.3386 / 0.683 | 0.5019 / 0.981 | 0.3424 / 0.498 | +0.068 |
| **`end_state`** | **0.3292 / 0.622** | **0.4977 / 0.992** | **0.3454 / 0.511** | **+0.071** |

Paired differences in Brier score (95% bootstrap intervals):

| `end_state` against | next action | possession end | final third |
|---|---|---|---|
| base rate | -0.045 (-0.051, -0.040) | -0.013 (-0.018, -0.008) | -0.155 (-0.163, -0.147) |
| `ball` | -0.020 (-0.025, -0.016) | -0.011 (-0.015, -0.006) | -0.018 (-0.024, -0.013) |
| `gradient_boosting` | -0.009 (-0.014, -0.004) | -0.004 (-0.009, +0.001) | +0.003 (-0.002, +0.008) |

It is still the only retrieval method with a clearly better possession-end Brier score than
the base rate, and it beats `ball` on every target. Against gradient boosting it is better on
next action and level on possession end and final third. In log-loss it beats `ball` on every
target and gradient boosting on next action (-0.061, -0.077 to -0.046); on possession end
they are level (+0.012, -0.002 to +0.026), and on final third gradient boosting is better
(+0.013, +0.007 to +0.020). Like every retrieval method and gradient boosting, its
possession-end log-loss is worse than the base rate's (+0.027, +0.014 to +0.042), a property
of the forecast rule (`end_state_development.md`, section 11).

Without SoccerTrack (D8, 73 matches, 7,415 situations) its mean Brier gain is +0.073, against
`ball` +0.053 and gradient boosting +0.061. It is better than `ball` on every target (next
action -0.024, possession end -0.014, final third -0.021), and better than gradient boosting
on next action (-0.017) and possession end (-0.014), level on final third (-0.005, -0.011 to
+0.002). At k = 5, 10, 20 and 40 its mean gain over all 83 matches is +0.036, +0.057, +0.071
and +0.078 (`ball`: +0.019, +0.041, +0.055, +0.060).

**Against the 50-match evaluation.** Raw scores do not compare across the two corpora,
because the outcome mix changed (the next-action base rate's Brier score went from 0.361 to
0.375), so compare gains over the base rate. Mean Brier gain at k = 20:

| method | 50 matches | 83 matches |
|---|---|---|
| `play2vec` | +0.039 | +0.038 |
| `interaction` | +0.049 | +0.050 |
| `multi_agent` | +0.052 | +0.052 |
| `ball` | +0.053 | +0.055 |
| `gradient_boosting` | +0.055 | +0.068 |
| **`end_state`** | **+0.069** | **+0.071** |

The retrieval methods' gains barely moved; `end_state`'s change also includes its refitted
scales (above). Gradient boosting gained the most: it is fitted for each held-out match on
the other matches, now 82 instead of 49. It now beats `ball` on every target, where it was
level on next action and possession end, and its next-action log-loss is level with the
base rate's (+0.001), where it was clearly worse (+0.085). So `end_state`'s lead over it
narrowed: `end_state` minus gradient boosting went from -0.023 to -0.009 on next action and
from -0.019 (better) to -0.004 (level) on possession end, and stayed level on final third
(-0.000, then +0.003). Without SoccerTrack, gradient boosting's gain went from +0.037 to
+0.061, and `end_state` still beats it on next action and possession end.

### The first official evaluation (50 matches, before D36)

`stratalign evaluate`, every method, D16 record `2026-11-29_15-55-58_end-state` (commit
e11ee07, clean checkout, 51 min on 14 workers). k = 20, Brier / log-loss:

| method | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3610 / 0.668 | 0.5041 / 0.954 | 0.5006 / 0.694 | |
| `play2vec` | 0.3487 / 0.680 | 0.5089 / 1.023 | 0.3913 / 0.569 | +0.039 |
| `interaction` | 0.3374 / 0.644 | 0.5041 / 1.017 | 0.3775 / 0.552 | +0.049 |
| `multi_agent` | 0.3354 / 0.638 | 0.5029 / 1.011 | 0.3713 / 0.544 | +0.052 |
| `ball` | 0.3385 / 0.645 | 0.5027 / 1.021 | 0.3664 / 0.536 | +0.053 |
| `gradient_boosting` | 0.3402 / 0.754 | 0.5095 / 1.050 | 0.3507 / 0.510 | +0.055 |
| **`end_state`** | **0.3170 / 0.603** | **0.4903 / 0.988** | **0.3503 / 0.517** | **+0.069** |

Paired differences in Brier score (95% bootstrap intervals):

| `end_state` against | next action | possession end | final third |
|---|---|---|---|
| base rate | -0.044 (-0.051, -0.038) | -0.014 (-0.020, -0.008) | -0.150 (-0.160, -0.140) |
| `ball` | -0.021 (-0.027, -0.016) | -0.012 (-0.018, -0.007) | -0.016 (-0.023, -0.009) |
| `gradient_boosting` | -0.023 (-0.030, -0.016) | -0.019 (-0.026, -0.012) | -0.000 (-0.007, +0.007) |

It is the only retrieval method with a clearly better possession-end Brier score than the
base rate. Against gradient boosting it is better on next action and possession end, and
level on final third. In log-loss it beats `ball` and gradient boosting on every target
except final third against gradient boosting (+0.007, -0.002 to +0.017). Like every retrieval
method, its possession-end log-loss is worse than the base rate's (+0.034, +0.016 to +0.052),
a property of the forecast rule (`end_state_development.md`, section 11).

Without SoccerTrack (D8, 40 matches) its mean Brier gain is +0.070, against `ball` +0.050 and
gradient boosting +0.037, and it is better than `ball` on every target (next action -0.023,
possession end -0.017, final third -0.020). At k = 5, 10, 20 and 40 its mean gain is +0.036,
+0.057, +0.069 and +0.077 (`ball`: +0.016, +0.039, +0.053, +0.061 in the earlier record).

Adding the method changed nothing else: every other method's rows in `scores.csv` and
`comparisons.csv` are byte-identical to the previous record's
(`2026-11-28_13-22-47_full-gradient-boosting`), in both runs (D14). The development harness
had predicted these `end_state` scores to four decimals.

## Cost

A situation's features take about 1 ms (5.7 s for the 5,831 situations on one core). The
distance is computed by the same compiled kernel as the DTW distances (`dtw/banded.py`), as a
`GroupedCostDistance` of one frame, the end state, with no warping band and one `norm` term:
a one-cell DTW is exactly that cell's cost. So `FeatureIndex` and `stratalign benchmark` work
for it unchanged, and the index's results equal brute force exactly (tested). Moving
`distances_to` onto the kernel left `stratalign evaluate`'s `end_state` rows byte-identical
(`scores.csv` and the base-rate comparisons, both runs). Ranking the whole evaluation
corpus with `end_state` alone, both runs, takes 50 s on 14 workers with the 50 matches; in
the 83-match record its rankings took 98 s.

It has no `lower_bounds_to`, so `--retriever cascade` scores it by brute force.

**In the live search (D32).** A live query is a possession only `frames` frames old, and
the other distances compare it with each corpus situation's first `frames` frames
(`FeatureIndex.prefix`). The end-state analogue is each situation's end state *after* its
first `frames` frames: its state at the same point. `end_state_trajectory` computes that
state after every frame of a situation at once (row t is `end_state_features` of the first
t + 1 frames, checked exactly by a test), and `StateIndex`
(`nearest_neighbor_retrieval_algorithms/state_index.py`) stores it, so `prefix(frames)` is
an ordinary one-frame `FeatureIndex` over row `frames - 1`. At 5 s it is the evaluation's
`end_state`. On the 50-match corpus (5,831 situations) the states take 216 MB (125 x 37
numbers per situation) and 6.4 s to compute, and a live search takes about 2 ms (median,
95th percentile 3 ms; M4 Max, every core).

### Speed at scale (`stratalign benchmark`)

`stratalign benchmark --method end_state --threads 12` (record
`outputs/benchmarks/2026-11-29_17-12-02_m4-max-end-state-12t`, commit 778034f, clean
checkout, Apple M4 Max, nothing else running), against the other distances' runs with the
same settings after mirror invariance (D29; records `2026-11-28_14-15-57`, `14-18-44` and
`14-35-09`). 50 real queries, k = 20, one query at a time, 12 threads; the corpus grown with
augmented situations (speed only, D15). Median query latency, with build time and index size:

| corpus | `end_state` | `ball` | `multi_agent` | `interaction` |
|---|---|---|---|---|
| 10,000 | **1.8 ms** (10 s, 3 MB) | 2.4 ms (0.6 s, 20 MB) | 7.5 ms (2 s, 130 MB) | 27 ms (9 s, 170 MB) |
| 100,000 | **3.1 ms** (108 s, 30 MB) | 6.3 ms (12 s, 200 MB) | 27 ms (28 s, 1.3 GB) | 74 ms (97 s, 1.7 GB) |
| 1,000,000 | **13.3 ms** (1,082 s, 296 MB) | 46.6 ms (132 s, 2 GB) | 210 ms (283 s, 13 GB) | 556 ms (975 s, 17 GB) |

At 10^6 situations an `end_state` query takes 13.3 ms (95th percentile 15.7 ms, max 16.3 ms):
3.5 times faster than `ball`, 16 times faster than `multi_agent` and 42 times faster than
`interaction`. Its index is 7 to 57 times smaller (37 numbers per situation, against 125
frames of 2 to 17). Every exhaustive check (3 queries per size) returned identical results.

A re-run on 2026-11-30 at commit 0e704cc (record
`outputs/benchmarks/2026-11-30_21-21-03_m4-max-end-state-12t-rerun`; the working tree's
uncommitted changes were outside the code the benchmark runs, and another session's figure
script was running) reproduced it: the same index sizes, pruning and exhaustive checks,
median latency 2.0 / 2.9 / 13.2 ms at 10^4 / 10^5 / 10^6, and builds 3 to 4% slower
(10.5 / 111.5 / 1,129 s), 1,256 s for the whole run against 1,207 s.

Two things to read with it:

- **The "pruning" is not pruning.** With one frame and no band, the index's lower bound is the
  distance itself (less its 1e-9 safety margin), so the bounding pass *is* a brute-force pass
  over every candidate (6.9 ms of the 13.3 ms at 10^6), and only the first 2k = 40 are then
  rescored. The 100% "pruned" in `results.csv` means that, not that candidates were skipped.
  Because nothing is skipped, its latency does not depend on how dense the corpus is, so
  the D15 caveat (augmented variants make pruning easier) does not flatter it.
- **Building is the slow part.** Features take about 1 ms per situation, mostly
  `interaction_features`' per-frame loop for the carrier group, so 10^6 situations take 18
  minutes to index, like `interaction` (16 minutes) and unlike `ball` (2 minutes).

## Limits

- It looks at the last 0.2 s only (plus 0.2 s of history for velocities), so two situations
  that arrived at the same state by different routes are the same to it. On these targets
  that costs nothing measurable, but it is a different notion of a "similar situation" from
  the DTW distances'.
- The scales come from this corpus. A different corpus would give slightly different
  scales, and so slightly different neighbours: growing it from 50 to 83 matches swapped
  about 1 of each situation's 20 ("Refitted on 83 matches", above), and fitting on 20 random
  matches about 1 ("Fitted on fewer matches", above).
