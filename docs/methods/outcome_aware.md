# Outcome-aware distance

Code: `src/distance_similarity_functions/outcome_aware.py` (`OutcomeAwareDistance`,
`OutcomeAwareFitter`). Evaluation method: `outcome_aware`.

Two situations are close when their end states look alike *and* a model expects the same
outcomes of them. It is the `end_state` distance (`end_state.md`) with one more term, and
it is learned: the model is fitted on the outcomes of other situations.

## The distance

**State.** Each situation's state is its 37 normalised `end_state` features, unchanged.

**Outcome model.** For each of the three D6 outcomes (next action, possession end, final
third) a logistic regression predicts the class probabilities from the state:

- inputs: the 31 state features a left-right reflection leaves unchanged, and the squares
  of all 37 (68 inputs), each standardised by its mean and standard deviation over the
  situations the model is fitted on;
- L2 penalty, scikit-learn's `C` = 0.01 (`INVERSE_REGULARIZATION`), which is strong;
- fitted on the situations whose label for that outcome is defined.

**Distance.** With p_a and p_b the predicted probabilities of situations a and b,

    d(a, b)² = |state_a - state_b|² + 50 × Σ over outcomes |√p_a - √p_b|²

The first term is the squared `end_state` distance. In the second, |√p - √q|² is twice the
squared Hellinger distance between two distributions, so the term is 100 times the summed
squared Hellinger distance between the predicted outcome distributions. 50 is
`OUTCOME_WEIGHT`. With weight 0 the distance is `end_state`, which is why `end_state` is
evaluated as its ablation.

In code the two terms are one Euclidean distance over a 47-column vector: the 37 state
columns, then √50 times the 10 root probabilities (4 + 4 + 2 classes).

## Why add predicted outcomes

`end_state` weighs its 37 features equally. A forecast from precedents is good when the
precedents' outcome probabilities are close to the query's, and features differ in how
much they say about outcomes. Two earlier ways of using that failed
(`end_state_development.md`, sections 7 and 8): one learned weight per feature gained
nothing, and comparing situations by a classifier's predictions alone was no better than
the state.

Adding the predictions to the state works, a little. Among candidates that are about
equally close in state, the term prefers the ones the model expects the same of. On the
development matches a query keeps on average 16 of its 20 `end_state` neighbours and
replaces 4, and the outcome term is a median 8% of the squared distance to its neighbours.
The precedents still look as alike as `end_state`'s: the 20th neighbour is 4.11 away in
end-state distance, against 4.04.

**The gain is small because the room is small.** With k = 20 a forecast is the mean of 20
outcomes. Even if every precedent had exactly the query's outcome probabilities, the
forecast would miss by the sampling noise of 20 draws, about 0.017 in mean Brier score.
`end_state` at k = 20 is already about that far, and no further, from the best forecaster
its features support (`outcome_aware_development.md`, section 2). No distance can remove
that noise, short of returning precedents that do not resemble the query. What a better
distance can still do is a few thousandths at k = 20, and more at larger k, where
neighbourhoods are wider and choosing well within them matters more.

## It is learned (D6)

- `OutcomeAwareFitter` fits the model on the situations it is given. In the evaluation
  that is every match but the held-out one (`per_fold_rankings`), so the held-out match's
  outcomes never reach the distance its queries are ranked with.
- The model always learns all three D6 outcomes, whichever targets a run scores.
- A candidate's predicted probabilities come from a model that was fitted on that
  candidate's own outcome. That could let outcomes leak into the choice of neighbours.
  It does not, measurably: giving every candidate predictions from a model that never saw
  it changed nothing (`outcome_aware_development.md`, section 4).
- The distance never reads a candidate's outcome directly, only its state.

## Invariances and completeness

As `end_state`. The model's inputs are unchanged by a reflection, so it predicts the same
for a situation and its mirror image; only the state's six y columns change sign
(`mirror_columns`), and a mirrored copy is at distance 0 (D29, tested). Player order does
not matter, because the state does not depend on it. Missing ball or player observations
raise.

## How it was developed (D6: no tuning on test matches)

The same split as `end_state`: 26 development matches for every choice, 24 test matches
looked at once. The full log, with every experiment and negative result, is
[outcome_aware_development.md](outcome_aware_development.md).

Leave one match out within each half, k = 20, mean Brier gain over the base rate:

| | development | test |
|---|---|---|
| `ball` | +0.0504 | +0.0503 |
| `end_state` | +0.0694 | +0.0665 |
| **`outcome_aware`** | **+0.0735** | **+0.0706** |
| `outcome_aware` minus `end_state`, in mean Brier score | -0.0041 (-0.0062 to -0.0016) | -0.0041 (-0.0061 to -0.0019) |

The effect is the same on the matches it was designed on and on the ones it was not. On
the test matches it is larger at k = 40 (-0.0056, -0.0071 to -0.0042) and not
distinguishable from zero at k = 5 (-0.0016, -0.0058 to +0.0022). Without SoccerTrack it is
-0.0061 (-0.0088 to -0.0034). Brier score improves on all three targets. Log-loss improves
on next action and final third and is slightly worse on possession end (0.979 against
0.974).

**One part did not survive the test matches.** The version frozen on the development
matches also had two new state features: the time until an attacker can reach the moving
ball, and whether the ball leaves the pitch first. They looked worth +0.003 on the
development matches and were worth nothing on the test matches, so they were removed.
That decision used the test matches. It took a part away rather than picking a better
score: the final design's test gain (+0.0706) is 0.0001 below the frozen version's. The
log's section 7 has both.

In short, from the log:

- **`end_state` is close to the ceiling at k = 20**, which is set by the noise of 20
  outcomes.
- **The outcome term is the only thing found that adds to it and holds on the test
  matches.** New state features (who reaches the ball, the ball's history) either did
  nothing or did not hold.
- **A per-frame ball speed is a dataset detector.** SoccerTrack's position grid makes
  one-frame speeds jump to 26 m/s, a model picks that up, and SoccerTrack labels outcomes
  differently. No such feature is used, and the distance was checked for it: its
  features cannot identify the dataset, its neighbours come from the same datasets as
  `end_state`'s, and the gain is the same when the model is told the dataset.

## The official evaluation (all 50 matches)

`stratalign evaluate`, every method, D16 record `2026-11-29_18-35-43_outcome-aware` (commit
23176ba, clean checkout, 49 min on 14 workers). Here every model is fitted on 49 matches.
k = 20, Brier / log-loss:

| method | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3610 / 0.668 | 0.5041 / 0.954 | 0.5006 / 0.694 | |
| `ball` | 0.3385 / 0.645 | 0.5027 / 1.021 | 0.3664 / 0.536 | +0.053 |
| `gradient_boosting` | 0.3402 / 0.754 | 0.5095 / 1.050 | 0.3507 / 0.510 | +0.055 |
| `end_state` | 0.3170 / 0.603 | 0.4903 / 0.988 | 0.3503 / 0.517 | +0.069 |
| **`outcome_aware`** | **0.3138 / 0.599** | **0.4863 / 0.985** | **0.3436 / 0.508** | **+0.074** |

The other methods' rows are in `end_state.md` and are unchanged.

Paired differences in Brier score (95% bootstrap intervals):

| `outcome_aware` against | next action | possession end | final third |
|---|---|---|---|
| base rate | -0.047 (-0.054, -0.040) | -0.018 (-0.025, -0.011) | -0.157 (-0.168, -0.146) |
| `ball` | -0.025 (-0.031, -0.019) | -0.016 (-0.023, -0.010) | -0.023 (-0.030, -0.016) |
| `end_state` | -0.0032 (-0.0056, -0.0009) | -0.0040 (-0.0068, -0.0015) | -0.0067 (-0.0098, -0.0037) |
| `gradient_boosting` | -0.026 (-0.033, -0.019) | -0.023 (-0.031, -0.016) | -0.007 (-0.014, +0.000) |

- **Against `end_state`** it is better on every target in Brier score, and every interval
  excludes zero. The mean difference is -0.0046. In log-loss it is better on final third
  (-0.009, -0.013 to -0.005) and not clearly different on next action (-0.004, -0.012 to
  +0.004) or possession end (-0.003, -0.013 to +0.007). `comparisons.csv` holds this
  comparison as `end_state` against `outcome_aware`, with the opposite sign.
- **Against `ball`** it is better on every target, in Brier score and log-loss.
- **Against `gradient_boosting`** it is better on next action and possession end, and not
  clearly different on final third. That baseline is untuned; a regularised logistic
  regression beats every retrieval method (`outcome_aware_development.md`, section 9).
- **Possession-end log-loss** is worse than the base rate's (+0.031, +0.013 to +0.049), as
  for every retrieval method. That is a property of the forecast rule
  (`end_state_development.md`, section 11).
- **Every k.** Mean gain at k = 5, 10, 20 and 40: +0.039, +0.061, +0.074 and +0.082, against
  `end_state`'s +0.036, +0.057, +0.069 and +0.077.
- **Without SoccerTrack** (D8, 40 matches): +0.074, against `end_state` +0.070, `ball` +0.050
  and `gradient_boosting` +0.037. Against `end_state`: next action -0.0016 (-0.0046 to
  +0.0014), possession end -0.0036 (-0.0067 to -0.0006), final third -0.0095 (-0.0134 to
  -0.0056). So without SoccerTrack the gain on next action is not clear.

`stratalign evaluate` reports leave one match out over all 50 matches, so the development
matches are queries there too. Read the test-match figures above as the clean estimate.

Adding the method changed nothing else: every row of the previous record
(`2026-11-29_15-55-58_end-state`) is in this one byte for byte and in the same order, in
both runs (D14). The new rows are `outcome_aware`'s and the comparison of `end_state`
against it.

## Cost

A situation's state costs what `end_state`'s does (about 1 ms). Fitting is three logistic
regressions on 68 inputs. In the official evaluation, computing the states, fitting 50
distances and ranking all 5,831 situations took 19 s on 14 workers (`end_state`: 24 s).
The distance is a one-frame `GroupedCostDistance` like
`end_state`, with 47 columns instead of 37, so the DTW kernel and `FeatureIndex` compute it
unchanged, and the index's results equal brute force exactly (tested). It has no
`lower_bounds_to`, so `--retriever cascade` scores it by brute force.

## Limits

- **It needs labelled outcomes.** `end_state` can be computed for any tracking data. This
  distance must first be fitted on situations with outcome labels, and its neighbours are
  tuned to those outcomes (here the three D6 targets), not to similarity in general.
- **The gain is small**: 0.004 in mean Brier score at k = 20, a quarter of what
  `end_state` gains over `ball`.
- **Its own model forecasts better than it does.** Used directly as a classifier, the
  logistic regression scores +0.0814 on the test matches, against this distance's +0.0706
  at k = 20 and +0.0763 at k = 40 (`outcome_aware_development.md`, section 9). Retrieval
  is for finding precedents, not for the most accurate forecast.
- **Its settings** (C, the weight, the squared inputs) were chosen on the development
  matches at k = 20.
- It is not in the live search (P4-c) or the speed benchmark, which have no step that
  fits a distance.
- Everything `end_state.md` lists under its limits applies to the state.
