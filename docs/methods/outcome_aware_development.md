# How the outcome-aware distance was found: the full experiment log

Every experiment behind `OutcomeAwareDistance` (`outcome_aware.md`), in the order it was
run, with its numbers, the negative results included. The question was whether any distance
can beat `end_state` (`end_state.md`, `end_state_development.md`). Work done on 2026-11-29.

Unless a line says otherwise, a number is the **mean Brier gain over the base rate**: the
base rate's multi-class Brier score minus the method's, averaged over the three D6 targets,
at k = 20, leave one match out. Higher is better. A **Δ** is a difference in mean Brier
score between two distances, the first minus the second, so **negative means the first is
better**. Its 95% interval comes from bootstrapping matches.

## 1. Set-up

The same development / test split as `end_state` (`end_state_development.md`, section 1):
26 development matches (2,975 situations) and 24 test matches (2,856). Every choice below
was made on the development matches, by leave one match out within them. The test matches
were looked at once, in section 7.

The same copy of the D6 protocol over precomputed distance matrices was used. It reproduced
`end_state` on the development matches exactly (+0.0694).

A learned distance needs one more rule. Whenever a model was fitted, it was fitted once
per held-out match, on the other matches' situations and outcomes only, and that match's
queries were ranked with it. This is what `per_fold_rankings` does in the evaluation.

The exploration code was throwaway scripts, not part of the repository.

## 2. How much room is there above `end_state`?

### A classifier on the same features

Regularised logistic regression (standardised inputs), leave one match out within the
development matches:

| inputs | mean gain |
|---|---|
| `end_state`'s 37 features, C = 0.01 | +0.0791 (next action +0.0448, possession end +0.0242, final third +0.1683) |
| the same over four time blocks (148 inputs), C = 0.003 / 0.01 / 0.03 | +0.0773 / +0.0762 / +0.0734 |
| the 37 and their squares, C = 0.01 | +0.0825 |
| the 37 and their squares, C = 0.003 | +0.0807 |
| `end_state` retrieval, k = 20, for comparison | +0.0694 |

Earlier frames add nothing, for a classifier too. Squares add +0.003: the outcome
probabilities are curved in the features.

### The noise of 20 outcomes

A precedent forecast is the mean of 20 outcomes (and one pseudo-observation). Suppose the
20 precedents had exactly the query's own outcome probabilities p. The forecast would still
miss p by sampling noise: summed over classes its variance is 20 / 21² × Σ p(1 − p), which
is 4.5% of the Brier score of p itself. With Brier scores near 0.33, 0.49 and 0.35 that is
about 0.015, 0.022 and 0.016, or 0.017 on average. So `end_state`'s +0.0694 is what a
forecaster worth about +0.086 scores once it is cut down to 20 outcomes.

The same sum at every k, on the development matches:

| k | `end_state` gain | noise of k outcomes | gain before noise |
|---|---|---|---|
| 5 | +0.0344 | 0.052 | +0.086 |
| 10 | +0.0532 | 0.031 | +0.084 |
| 20 | +0.0694 | 0.017 | +0.086 |
| 40 | +0.0732 | 0.009 | +0.082 |
| 80 | +0.0735 | 0.005 | +0.078 |

Two readings:

- **Up to k = 20 the neighbours' probabilities are already about right.** The gain before
  noise is flat at +0.086 from k = 5 to 20 and only falls beyond that, as the neighbourhood
  grows. At k = 20 almost all of the gap to a perfect forecaster of the same information is
  noise, and no distance can remove it: the precedents' outcomes are independent draws, and
  a distance may not look at them. A distance could only reduce it by returning precedents
  that are *not* like the query (ones with more certain outcomes that average to the
  query's probabilities), which is not precedent retrieval.
- **+0.086 is more than any classifier fitted here reaches** (+0.079 to +0.083). So a
  distance built only from a classifier's predictions cannot beat `end_state` at k = 20.
  Section 4 confirms it.

What is left for a better distance at k = 20 is a few thousandths, from two sources:
neighbours whose probabilities are slightly closer to the query's, and information the 37
features lack. Sections 3 and 4 try both. At larger k there is more room.

## 3. New information for the state

### Who reaches the ball next

45% of development situations end with no ball carrier (the ball is in flight or loose,
median speed 8 m/s). `end_state` then gives the four carrier features their corpus mean.
New features were built for those moments. The ball keeps its velocity over the last 0.2 s.
Each player runs straight, at 7 m/s, to the earliest point of the ball's path they can
reach, within 4 s. From that: the first attacker's and the first defender's arrival time,
their difference, the point where the attacker meets the ball, the pressure and support on
that attacker, the time until the ball leaves the pitch, and whether it leaves before any
attacker arrives.

Each added to the 37 `end_state` features (Δ against `end_state`):

| added | Δ | 95% interval |
|---|---|---|
| attacker arrival time | -0.0017 | -0.0038 to +0.0003 |
| ball out before an attacker arrives | -0.0024 | -0.0052 to -0.0002 |
| both | -0.0029 | -0.0063 to -0.0004 |
| both, and defender arrival time | -0.0019 | -0.0052 to +0.0008 |
| defender arrival time | +0.0009 | -0.0004 to +0.0023 |
| arrival margin (defender minus attacker) | -0.0009 | -0.0026 to +0.0007 |
| pressure on the receiving attacker | +0.0001 | -0.0009 to +0.0013 |
| support of the receiving attacker (nearest / nearest three) | +0.0023 / +0.0015 | both above zero (worse) |
| meeting point (x, y, goal distance, nearest defender), receiver position | -0.0004 to +0.0004 | all include zero |
| time until the ball leaves the pitch | +0.0009 | -0.0007 to +0.0024 |

Replacing the carrier group with the receiver's pressure and support, defined for every
situation, made things worse: +0.0058 (+0.0029 to +0.0090). The mean-filled carrier
features, with the flag that says no one is on the ball, do better.

Runner speed and horizon were set in advance (7 m/s, 4 s). Other values, for the pair
"attacker arrival time, ball out first": 5 or 6 m/s gave nothing (-0.0010 to +0.0008); 7 to
9 m/s and horizons of 3, 4 and 6 s all gave -0.0021 to -0.0033. Without SoccerTrack the
pair gave -0.0023 (-0.0049 to +0.0001).

So one pair of features looked worth +0.003 on the development matches, with an interval
that barely excludes zero. **It did not hold on the test matches** (section 7) and is not
in the final distance.

### The ball's history, and a dataset detector

A logistic regression on the 37 features plus one candidate group shows whether the group
carries anything a model can use (Δ against the 37 alone, +0.0791):

| added to the classifier | Δ | 95% interval |
|---|---|---|
| the arrival features (5) | -0.0020 | -0.0037 to -0.0000 |
| players in the box, attackers in the attacking third | -0.0010 | -0.0017 to -0.0002 |
| mean player speed per team | -0.0008 | -0.0017 to +0.0001 |
| ball or team velocity over 1 s, ball progress, start state, relative lines, defender ring, nearest defender's position, carrier's velocity | -0.0000 to +0.0004 | all include or exceed zero |
| ball speed over 0.2 s: mean, minimum and peak over the last 1 s, 2 s and the window; accelerations; time since the ball was slow or fast; turn angles | -0.0009 to +0.0004 | |
| **peak one-frame ball speed in the last second** | **-0.0032** | -0.0051 to -0.0009 |

The last one is not football. Its median is 12.4 m/s in IDSSE, 9.6 in Metrica, 14.9 in PFF
and **26.3 in SoccerTrack**: 26.25 m/s is one cell of SoccerTrack's 1.05 m position grid in
one frame (D3). The feature recognises SoccerTrack, whose next action is a pass 92% of the
time by annotation convention (`end_state_development.md`, section 3), and all of its gain
is on next action (+0.0542 against +0.0448). The same speed measured over 0.2 s carries
nothing. It was rejected. **Any quantity computed over one frame is a dataset detector in
this corpus.** A model that learns from outcomes will use one if given it, so the checks
in section 6 matter for every learned method.

## 4. An outcome term

Idea: keep the `end_state` distance, and add a term that separates situations a model
expects different outcomes from. For each held-out match, one logistic regression per
target was fitted on the other matches. Each situation got a vector of the model's
predictions, and the squared distance became

    |state_a - state_b|² + λ |prediction_a - prediction_b|²

The model's inputs are unchanged by a left-right reflection (only the columns a reflection
leaves alone, plus squares), so the term is mirror-invariant.

### Which predictions, which inputs

With the 31 mirror-even features as inputs (Δ against `end_state`, +0.0694):

| prediction vector | best λ | mean gain | Δ |
|---|---|---|---|
| standardised logits | 1 | +0.0705 | -0.0011 (-0.0032 to +0.0010) |
| probabilities | 50 | +0.0710 | -0.0015 (-0.0037 to +0.0006) |
| square roots of the probabilities | 50 | +0.0715 | -0.0021 (-0.0042 to +0.0001) |
| the predictions alone, no state (any of the three) | | +0.0646 to +0.0673 | +0.0022 to +0.0049 |

The predictions alone are worse than `end_state`, as section 2 predicted. Added to the
state they help a little. Square roots of probabilities were kept: their squared distance
is twice the squared Hellinger distance between the two predicted distributions.

The rest of this section was run with the two arrival features of section 3 in the state
(39 features, +0.0724), which is what the development version used. Δ is against that
39-feature state:

| inputs to the model | C | λ = 10 | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| mirror-even features | 0.01 | -0.0004 | -0.0006 | -0.0014 | -0.0007 | +0.0006 |
| mirror-even features | 0.03 | -0.0008 | -0.0009 | -0.0022 | -0.0014 | +0.0001 |
| and every feature squared | 0.001 | -0.0005 | -0.0001 | -0.0012 | -0.0014 | -0.0005 |
| and every feature squared | 0.003 | -0.0005 | -0.0011 | -0.0023 | -0.0025 | -0.0008 |
| and every feature squared | 0.01 | -0.0012 | -0.0027 | **-0.0038** | -0.0034 | -0.0018 |
| and every feature squared | 0.03 | -0.0013 | -0.0031 | -0.0038 | -0.0036 | -0.0020 |

At C = 0.01 and λ = 50 the interval is -0.0061 to -0.0012. The optimum is flat: C from 0.01
to 0.03, λ from 25 to 100. **C = 0.01** (the value the `end_state` log had already used for
its logistic reference) and **λ = 50** were taken.

### What does not matter

All with squares, C = 0.01, on the 39-feature state (+0.0762 with λ = 50):

- **Predictions for the candidates made by a model that never saw them.** A model's
  predictions for its own training situations lean toward their outcomes, which could act
  as a classifier hiding inside the distance. To test it, each pair of matches got its own
  model, fitted without both. Result: +0.0755 (λ = 50) and +0.0749 (λ = 25), against
  +0.0762 and +0.0751. No difference, so the simpler version stays.
- **More inputs for the model only** (18 of the candidate features of section 3):
  +0.0755 to +0.0769, Δ within ±0.001.
- **Interaction inputs** (128 products with ball x, goal distance, carrier flag and ball
  speed): worse, +0.0015 to +0.0022.

### What does

- **Every target's predictions.** Without next action: +0.0013 worse (+0.0004 to +0.0022).
  Without possession end: +0.0011 (+0.0002 to +0.0020). Without final third: +0.0028
  (+0.0010 to +0.0049). One target's predictions alone are +0.0024 to +0.0033 worse than
  all three.
- **The state.** The predictions alone score +0.0715 at k = 20 (and +0.0825 at k = 80,
  where the state's finer detail matters less).

### Every k

| | k = 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| `end_state` | +0.0344 | +0.0532 | +0.0694 | +0.0732 | +0.0735 |
| 39-feature state | +0.0357 | +0.0571 | +0.0724 | +0.0745 | +0.0745 |
| 39-feature state and outcome term | +0.0409 | +0.0635 | +0.0762 | +0.0790 | +0.0805 |

## 5. Does the outcome term recognise datasets?

The datasets label outcomes differently (`end_state_development.md`, section 3), so a
model fitted on outcomes could learn to tell them apart and group situations by dataset.
Four checks, on the development matches, 39-feature version:

- **The features do not identify the dataset.** A logistic regression predicting the
  dataset from the 39 state features, leave one match out, is right 51.6% of the time. Always
  guessing PFF is right 53.2% of the time. From the outcome term's columns: 51.6%.
- **Neighbours come from the same datasets as before.** Share of the 20 neighbours from
  the query's own dataset: IDSSE 0.147, PFF 0.595, SoccerTrack 0.285, against `end_state`'s
  0.146, 0.591, 0.277 and pool shares of 0.152, 0.532, 0.270.
- **A model that is told the dataset gains the same.** With one indicator per dataset
  among the model's inputs (so that label conventions go to the indicators), and the
  indicators then held fixed when predicting: +0.0751 (λ = 50) and +0.0759 (λ = 100),
  against +0.0762.
- **Without SoccerTrack** (D8; everything refitted on the 21 remaining development
  matches): +0.0724 against `end_state`'s +0.0667, Δ -0.0057 (-0.0094 to -0.0025).

By query dataset, Δ against `end_state`: IDSSE +0.0006, Metrica +0.0056 (one match), PFF
-0.0096, SoccerTrack -0.0075.

## 6. The development version

Frozen before any look at the test matches:

- state: the 37 `end_state` features, attacker arrival time and ball out first (39);
- outcome model: per target, logistic regression with C = 0.01 on the 33 mirror-even
  state columns and all 39 squares, standardised on the training situations;
- squared distance: the state's, plus 50 times the squared distance between the square
  roots of the predicted probabilities.

It was written as a module in `src/` and checked against the experiments on the
development matches: +0.0760 against the experiment's +0.0762 (the module standardises
over every training situation, the experiment over each target's labelled ones). Its state
equalled the experiment's features to 1e-10.

## 7. The one look at the test matches, and what it changed

Leave one match out within the 24 test matches, k = 20:

| distance | next action | possession end | final third | mean gain |
|---|---|---|---|---|
| base rate | 0.3572 | 0.5041 | 0.5008 | |
| `ball` | 0.3350 | 0.5075 | 0.3687 | +0.0503 |
| `end_state` | 0.3195 | 0.4889 | 0.3542 | +0.0665 |
| 39-feature state alone | 0.3181 | 0.4899 | 0.3570 | +0.0657 |
| development version (39-feature state and outcome term) | 0.3147 | 0.4871 | 0.3481 | +0.0707 |

- Development version against `end_state`: Δ -0.0042 (-0.0069 to -0.0015). On the
  development matches it had been -0.0066 (-0.0102 to -0.0032).
- **The outcome term held.** Against the 39-feature state alone: Δ -0.0050 (-0.0070 to
  -0.0030).
- **The arrival features did not.** The 39-feature state against `end_state`: Δ +0.0008
  (-0.0021 to +0.0032). On the development matches it had been -0.0029.

The two parts were then separated, on both halves:

| | development | test |
|---|---|---|
| outcome term on the 37 `end_state` features, against `end_state` | -0.0041 (-0.0062 to -0.0016) | -0.0041 (-0.0061 to -0.0019) |
| adding the arrival features to that | -0.0025 (-0.0056 to +0.0004) | -0.0001 (-0.0022 to +0.0019) |

The outcome term is worth the same on the matches it was designed on and on the ones it
was not. The arrival features are worth nothing on the test matches, so their development
gain was noise. **They were dropped.** The final distance is `end_state` plus the outcome
term.

That choice used the test matches, so it is recorded here plainly. It removed a part; it
did not pick the better of two scores (the final design's test gain, +0.0706, is 0.0001
*below* the development version's). The row "outcome term on the 37 features" above is the
final design. Its development figure was measured before the test look (section 4, as
"without the arrival features": +0.0734).

## 8. The final design

`src/distance_similarity_functions/outcome_aware.py`. Leave one match out within each
half, k = 20, Brier / log-loss:

| | next action | possession end | final third | mean gain |
|---|---|---|---|---|
| **development matches** | | | | |
| base rate | 0.3666 / 0.675 | 0.5049 / 0.957 | 0.5002 / 0.693 | |
| `ball` | 0.3505 / 0.675 | 0.5053 / 1.033 | 0.3648 / 0.532 | +0.0504 |
| `end_state` | 0.3278 / 0.629 | 0.4897 / 0.999 | 0.3458 / 0.511 | +0.0694 |
| `outcome_aware` | 0.3250 / 0.621 | 0.4885 / 0.999 | 0.3376 / 0.500 | +0.0735 |
| **test matches** | | | | |
| base rate | 0.3572 / 0.666 | 0.5041 / 0.954 | 0.5008 / 0.694 | |
| `ball` | 0.3350 / 0.653 | 0.5075 / 1.033 | 0.3687 / 0.542 | +0.0503 |
| `end_state` | 0.3195 / 0.614 | 0.4889 / 0.974 | 0.3542 / 0.524 | +0.0665 |
| `outcome_aware` | 0.3165 / 0.601 | 0.4873 / 0.979 | 0.3465 / 0.512 | +0.0706 |

`outcome_aware` against `end_state`, on the test matches:

- k = 20: Δ -0.0041 (-0.0061 to -0.0019). By target: next action -0.0030, possession end
  -0.0016, final third -0.0077.
- Other k: k = 5, -0.0016 (-0.0058 to +0.0022); k = 10, -0.0032 (-0.0063 to -0.0006);
  k = 40, -0.0056 (-0.0071 to -0.0042). Mean gains at k = 5 / 10 / 20 / 40: +0.0346 / +0.0570 /
  +0.0706 / +0.0763, against `end_state`'s +0.0330 / +0.0538 / +0.0665 / +0.0706.
- Without SoccerTrack (refitted within the 19 remaining test matches): +0.0738 against
  +0.0677, Δ -0.0061 (-0.0088 to -0.0034).
- By query dataset: IDSSE -0.0006, Metrica -0.0033, PFF -0.0049, SoccerTrack -0.0042.
- Share of neighbours from the query's own dataset: IDSSE 0.116, PFF 0.592, SoccerTrack
  0.310, against `end_state`'s 0.116, 0.589, 0.309.
- Log-loss is better on next action and final third, and slightly worse on possession end
  (0.979 against 0.974).

Against `ball` on the test matches: Δ -0.0203 (-0.0266 to -0.0147).

On the development matches: Δ against `end_state` -0.0041 (-0.0062 to -0.0016); at k = 5,
10 and 40, -0.0025, -0.0048 and -0.0041; without SoccerTrack -0.0029 (-0.0065 to +0.0007).

The module's distances agree with the experiment's to 6e-7 on both halves, and its states
equal `EndStateDistance`'s exactly.

### How different are the neighbours?

On the development matches, a query keeps on average 16.2 of its 20 `end_state`
neighbours; about 4 change. The outcome term is a median 7.6% of the squared distance to
those neighbours (quartiles 4.1% and 13.2%), and 17% between random pairs. The 20th
neighbour is 4.11 away in end-state distance, against 4.04 for `end_state`'s own 20th. So
the precedents still look as alike as before. The term decides between candidates that
were about equally close.

## 9. Against logistic regression used directly

The model inside the distance is also a forecaster on its own: fit it on the other
matches, and use its predicted probabilities as the forecast, retrieving nothing. Leave
one match out within each half, with the distance's own settings (the 37 features and
their squares, C = 0.01), so nothing was tuned for this:

| | development | test |
|---|---|---|
| logistic regression, 37 features and squares | +0.0822 | +0.0814 |
| logistic regression, 37 features | +0.0791 | +0.0791 |
| `outcome_aware`, k = 40 | +0.0773 | +0.0763 |
| `outcome_aware`, k = 20 | +0.0735 | +0.0706 |
| `end_state`, k = 20 | +0.0694 | +0.0665 |

**The classifier is better than every retrieval method.** On the test matches,
`outcome_aware` at k = 20 is 0.0108 worse in mean Brier score (+0.0072 to +0.0143), and
`end_state` 0.0149 worse (+0.0111 to +0.0188). At k = 40 `outcome_aware` is still 0.0051
worse (+0.0020 to +0.0085). The classifier is better on all three targets, and far better in
log-loss: 0.561 / 0.899 / 0.499 on the test matches, against `outcome_aware`'s 0.601 / 0.979 /
0.512. It is the only method here whose possession-end log-loss beats the base rate's
(0.954).

The gap at k = 20 is about the noise of 20 outcomes (section 2): the classifier estimates
each probability from every training situation, a precedent forecast from 20 of them. So
retrieval is not the way to get the best forecast from these features. What it gives is
the precedents themselves, and the forecast scores measure how well a distance chooses
them. The comparisons between distances stand. A claim that retrieval beats a classifier
does not: `gradient_boosting` loses to `end_state` only because it is untuned
(`end_state_development.md`, section 8).

This was a second computation on the test matches, of a different thing (a baseline, with
settings fixed beforehand). Nothing was chosen from it.

## 10. The official evaluation

`stratalign evaluate` over all 50 matches, every method (D16 record
`2026-11-29_18-35-43_outcome-aware`, commit 23176ba, clean checkout, 2,918 s on 14 workers).
The full tables are in `outcome_aware.md`. In brief:

- `outcome_aware` k = 20 Brier: next action 0.3138, possession end 0.4863, final third
  0.3436; mean gain +0.0740, against `end_state` +0.0694, `ball` +0.0527 and gradient
  boosting +0.0551.
- Against `end_state`, Brier: -0.0032, -0.0040 and -0.0067, every interval below zero; mean
  -0.0046. That is a little more than within either half (-0.0041). Here the model is
  fitted on 49 matches instead of 23 to 25, which may be why.
- Mean gain at k = 5 / 10 / 20 / 40: +0.0393 / +0.0609 / +0.0740 / +0.0815, against `end_state`'s
  +0.0364 / +0.0574 / +0.0694 / +0.0770.
- Without SoccerTrack: +0.0744, against `end_state` +0.0696. By target against
  `end_state`: -0.0016 (interval includes zero), -0.0036 and -0.0095.
- Ranking took 19 s (13 s without SoccerTrack), states and 50 fits included.
- **D14.** Every row of the previous record (`2026-11-29_15-55-58_end-state`) is in this
  one byte for byte and in the same order, in both runs: 121 score rows and 169 comparison
  rows each. The new rows are `outcome_aware`'s (12 score rows, 18 comparison rows) and
  the comparison of `end_state` against it (6 rows).
- After that run two things changed in the code, neither in behaviour: the `--retriever`
  help text, and how `OutcomeModel` and `OutcomeAwareDistance` compare for equality. A
  rerun of `stratalign evaluate --methods end_state outcome_aware` then wrote rows
  byte-identical to the official record's, in both runs.

## 11. Not done

- The outcome-aware distance is not in the live search (P4-c) or the speed benchmark. It
  works with `FeatureIndex` (tested), but it has to be fitted first.
- The model's settings (C, the weight, squares) were chosen on the development matches at
  k = 20 only.
- `gradient_boosting`, the classifier baseline, is still untuned
  (`end_state_development.md`, section 8). The logistic regression of section 9 is not an
  evaluation method. Whether it should be reported as the baseline is an open question in
  `decisions.md`.
