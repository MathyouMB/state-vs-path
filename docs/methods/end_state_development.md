# How the end-state distance was found: the full experiment log

Every experiment behind `EndStateDistance` (`end_state.md`), in the order it was run, with
its numbers, the negative results included. Also recorded here are findings about the
corpus, the other methods and the forecast rule that came up along the way. Work done on
2026-11-29.

Unless a line says otherwise, a number is the **mean Brier gain over the base rate**: the
base rate's multi-class Brier score minus the method's, averaged over the three D6 targets,
at k = 20, leave one match out. Higher is better. A **Δ** is a difference in mean Brier
score between two distances (negative = the first is better), with a 95% interval from
bootstrapping matches.

## 1. Set-up

### The development / test split (D6: no tuning on test matches)

Matches were split in half within each dataset, at random (numpy `default_rng(2026)`,
shuffling each dataset's sorted match ids and taking the first half, rounded up):

| | matches | situations |
|---|---|---|
| development | 26: Metrica Sample_Game_2; IDSSE J03WMX, J03WN1, J03WOY, J03WQQ; PFF 10513, 10517, 3813, 3815, 3817, 3818, 3819, 3821, 3829, 3834, 3836, 3841, 3842, 3845, 3849, 3858; SoccerTrack 118576, 118577, 128057, 128058, 132877 | 2,975 |
| test | 24: Metrica Sample_Game_1; IDSSE J03WOH, J03WPY, J03WR9; PFF 10505, 10510, 10512, 10515, 3816, 3823, 3824, 3828, 3831, 3832, 3837, 3838, 3839, 3854, 3859; SoccerTrack 117092, 117093, 118575, 118578, 132831 | 2,856 |

All design choices used development matches only. Each experiment ran leave one match out
*within* the development matches: the queries and the precedents both came from them, so no
test label was ever seen. The test matches were scored once, at the end (section 9).

Exactly: one generator for the four datasets, taken in alphabetical order (IDSSE, Metrica,
PFF, SoccerTrack); each dataset's match ids sorted as strings, shuffled, and the first half,
rounded up, are development. This reproduces the lists above.

**The 33 PFF matches added by D36 (D39).** They were split by the same rule on their own,
with a new `default_rng(2026)`: their sorted ids shuffled, and the first 16 joined the
development matches, so PFF has 32 of each. None of the design used them.

| | added matches | situations |
|---|---|---|
| development | 16: PFF 10503, 10506, 10509, 10516, 3814, 3820, 3827, 3840, 3843, 3844, 3846, 3848, 3851, 3852, 3853, 3857 | 1,532 |
| test | 17: PFF 10502, 10504, 10507, 10508, 10511, 10514, 3812, 3822, 3825, 3826, 3830, 3833, 3835, 3847, 3850, 3855, 3856 | 1,725 |

With them there are 42 development matches (4,507 situations) and 41 test matches (4,581).
The test matches were scored again on the 41 (`end_state.md`, "How it was developed").

**Without SoccerTrack (D57).** SoccerTrack is left out of the checkpoint paper's evaluation,
and its 10 matches (5 development, 5 test) out of both lists. That leaves 37 development
matches (Metrica 1, IDSSE 4, PFF 32) and 36 test matches (Metrica 1, IDSSE 3, PFF 32), still
half of each dataset's. Nothing was redrawn.

### A copy of the protocol, checked against `stratalign evaluate`

The experiments ran on precomputed distance matrices (5,831 x 5,831), with a copy of the D6
forecast: the k nearest labelled precedents from other matches, ties broken by
(match_id, id), add-one-smoothed base rate of the other matches, shrinkage by 1
pseudo-observation. On the full corpus with `ball`, it reproduced the official `scores.csv`
(evaluation `2026-11-28_13-22-47_full-gradient-boosting`) to 6 decimals, Brier and
log-loss, every target, at k = 5, 20 and 40. The DTW matrices were built with each
distance's own `distances_to` on 14 processes: `ball` 44 s, `multi_agent` 114 s,
`interaction` 184 s.

The exploration code was throwaway scripts, not part of the repository. This note records
their results.

### Noise level

Bootstrapping development matches, the 95% interval of a Δ between two similar distances is
about ±0.0015. Changes smaller than that were not acted on. Large changes are clearly real:
the first standardised end-state design against `ball` was Δ -0.0178 (-0.0229 to -0.0131).

## 2. Where things stood

From the last full evaluation (all 50 matches, mirror-invariant distances, k = 20):

- On **possession end**, every retrieval method is at the base rate in Brier score
  (0.503-0.509 against 0.504), and *worse* in log-loss (1.011-1.023 against 0.954).
- On **final third**, gradient boosting (0.351) beat every retrieval method (best `ball`,
  0.366).
- On **next action**, the retrieval methods (best `multi_agent`, 0.335) beat gradient
  boosting (0.340), whose log-loss (0.754) was worse than the base rate's (0.668).
- Every retrieval method improves from k = 20 to k = 40. The neighbours' outcomes are noisy, so
  averaging more of them helps more than closer neighbours do.
- `multi_agent` and `interaction` were no better than `ball`: within 0.003 on next action and
  possession end, and worse on final third (0.371 and 0.378 against 0.366). The three
  interaction ablations moved the interaction distance by at most 0.0025 on any target.

On the development matches: base rate 0.3666 / 0.5049 / 0.5002 (next action / possession end /
final third, Brier).

| distance | next action | possession end | final third | mean gain |
|---|---|---|---|---|
| `ball` | 0.3505 | 0.5053 | 0.3648 | +0.0504 |
| `multi_agent` | 0.3467 | 0.5055 | 0.3752 | +0.0481 |
| `interaction` | 0.3491 | 0.5078 | 0.3737 | +0.0470 |

## 3. The dataset confound

SoccerTrack's outcome mix differs from the other datasets':

| dataset | next action: pass / shot / loss / stoppage | possession end: shot / turnover / out of play / foul won | final third: yes |
|---|---|---|---|
| IDSSE | 0.69 / 0.04 / 0.22 / 0.04 | 0.13 / 0.69 / 0.10 / 0.08 | 0.53 |
| Metrica | 0.76 / 0.02 / 0.20 / 0.02 | 0.11 / 0.74 / 0.09 / 0.07 | 0.72 |
| PFF | 0.73 / 0.03 / 0.23 / 0.02 | 0.09 / 0.64 / 0.20 / 0.07 | 0.52 |
| SoccerTrack | **0.92** / 0.02 / **0.06** / **0.00** | 0.11 / 0.72 / 0.18 / **0.00** | 0.44 |

SoccerTrack has almost no losses as a next action and no fouls at all, which looks like
an annotation convention (its BAS events), not football. A distance that grouped situations
by dataset (for example through SoccerTrack's 1 m position grid, D3) would gain for the
wrong reason. Two checks:

- **Same-dataset neighbours alone are worth nothing.** 20 random precedents from the query's
  own dataset score -0.0127, below the base rate. The dataset effect is smaller than the
  noise of averaging 20 outcomes.
- **No distance leans on it.** Share of the 20 neighbours from the query's own dataset
  (development matches):

  | query dataset | share of the pool | `end_state` | `ball` | `multi_agent` | `interaction` |
  |---|---|---|---|---|---|
  | PFF | 0.53 | 0.59 | 0.54 | 0.57 | 0.64 |
  | SoccerTrack | 0.27 | 0.28 | 0.29 | 0.30 | 0.30 |
  | IDSSE | 0.15 | 0.15 | 0.11 | 0.14 | 0.11 |
  | Metrica | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |

  Metrica's 0.00 is expected: one development match, and its own match is excluded.

## 4. Time: the end of the window beats the whole window

The 13 `multi_agent` features, normalised by its pitch-scale divisors and each group divided
by the square root of its size (so the Euclidean distance is close to its group RMS), compared
frame by frame (no DTW):

| frames compared | mean gain |
|---|---|
| every 5th frame of the 5 s | +0.0487 (`multi_agent` DTW: +0.0481) |
| last 50 frames (2 s) | +0.0548 |
| last 25 frames (1 s) | +0.0598 |
| last 5 frames (0.2 s) | +0.0598 |
| **last frame** | **+0.0606** |
| all frames, weighted exp(-age / 0.5 s) | +0.0593 |
| all frames, weighted exp(-age / 1 s) | +0.0572 |
| all frames, weighted exp(-age / 2 s) | +0.0533 |

So DTW adds nothing over frame-by-frame matching here, and the last frame alone beats
the whole 5 s. This was the turning point.

## 5. Which features

From here on, every feature is standardised (z-score over the development situations), mean
over a block of frames, NaN (an undefined carrier feature) filled with the mean, Euclidean
distance, mirror-invariant.

### Building up

| features | mean gain |
|---|---|
| 13 shape features, last frame | +0.0554 |
| + 4 interaction features + carrier flag (18), last frame | +0.0560 |
| + 19 extra features (37), last frame | +0.0655 |
| 37, mean of the last 5 frames | +0.0681 |
| 37, last 5 frames + last 25 frames | +0.0678 |
| 37, last 5 + first 5 frames | +0.0619 |
| 37, last 5 + last 25 + first 5 | +0.0632 |
| 37, last 5 + last 25 + first 5 + frames 50-75 | +0.0656 |
| 37 + touchline and byline distance, last 5 | +0.0698 (Δ -0.0017, -0.0033 to -0.0002) |

The 19 extras: ball velocity x/y and speed, goal distance and angle, defenders goal-side,
attackers ahead of the ball, defenders within 5 and 10 m and attackers within 10 m of the
ball, nearest defender and attacker distance, offside line (second-last defender), most
advanced attacker, the two team centroids' velocities, defenders in the shooting cone.
The byline distance is 52.5 m minus ball x, which after standardising is ball x again, so
adding it only doubled ball x's weight. It was not kept.

### One feature at a time

Each feature alone, mean over the last 5 frames. Only the "where on the pitch" features carry
much on their own:

| feature | alone |
|---|---|
| goal distance | +0.0453 |
| ball x | +0.0436 |
| deepest outfield defender | +0.0338 |
| offside line | +0.0336 |
| defending centroid x | +0.0301 |
| most advanced attacker | +0.0296 |
| attacking centroid x | +0.0252 |
| goal angle | +0.0127 |
| attackers ahead of the ball | +0.0087 |
| defenders goal-side | +0.0035 |
| each of the other 27 | -0.002 to -0.023 (below the base rate) |

A feature that is weak alone can still help in combination (section 5, ablation).
Many single features are counts with many ties, which makes their scores alone noisy.

### Leave one group out

From the 38 features (37 + touchline), +0.0701. Removing a group (Δ, positive = worse):

| group removed | Δ | 95% interval |
|---|---|---|
| team motion (4 centroid velocities) | +0.0048 | +0.0022 to +0.0075 |
| carrier: pressure, support x2, closing speed, carrier flag | +0.0044 | +0.0013 to +0.0074 |
| lines: deepest defender, offside line, most advanced attacker | +0.0032 | +0.0015 to +0.0048 |
| ball motion: velocity x/y, speed | +0.0031 | +0.0010 to +0.0054 |
| team positions: centroids | +0.0029 | +0.0014 to +0.0045 |
| team shape: compactness, width, depth | +0.0024 | +0.0002 to +0.0046 |
| counts around the ball | +0.0022 | -0.0006 to +0.0052 |
| touchline distance | +0.0020 | +0.0005 to +0.0037 |
| ball position | +0.0016 | +0.0004 to +0.0027 |
| goal distance and angle | +0.0014 | -0.0003 to +0.0029 |
| nearest defender and attacker | +0.0014 | +0.0002 to +0.0027 |

Every group helps, two within the noise. **The carrier interaction features help here
(+0.0044) though they did not help inside the 5 s DTW**, where `interaction` scored no
better than `multi_agent` and its ablations moved it by at most 0.0025. Compared at the
moment the outcome is decided, pressure and support carry information. Averaged along a
5 s alignment, they do not.

Doubling one group's weight did not help: ball position +0.0002, goal geometry -0.0008, lines
+0.0005, team positions +0.0005 (all within noise).

### Adding more

One group at a time, added to the 38 (Δ, positive = worse):

| added | Δ | 95% interval |
|---|---|---|
| carrier's velocity (nearest attacker to the ball): x, y, speed | +0.0033 | +0.0013 to +0.0052 |
| ball velocity over 1 s, and speed at the last frame | +0.0030 | +0.0009 to +0.0052 |
| open passing lanes: all, forward, under 25 m (no defender within 2 m of the line) | +0.0022 | +0.0004 to +0.0040 |
| team centroid velocity over 1 s | +0.0021 | +0.0006 to +0.0037 |
| Voronoi space control (pitch, attacking third, box, within 15 m of the ball, ahead of the ball) | +0.0019 | +0.0001 to +0.0038 |
| mean player speed per team | +0.0018 | +0.0001 to +0.0034 |
| nearest defender's position relative to the ball | +0.0016 | +0.0002 to +0.0033 |
| 2nd and 3rd nearest defender, mean of the nearest 3 | +0.0012 | -0.0002 to +0.0029 |
| ball's start state (position, speed, touchline distance at frame 0) | +0.0011 | -0.0008 to +0.0029 |
| relative lines (offside line minus ball x, most advanced attacker minus offside line) | +0.0011 | -0.0001 to +0.0025 |
| Voronoi control of the pitch, third and box only | +0.0010 | -0.0006 to +0.0026 |
| ball progress over the window (x, y change, furthest x) | +0.0007 | -0.0006 to +0.0023 |
| players in the box, attackers in the attacking third | +0.0005 | -0.0008 to +0.0019 |
| Voronoi control near and ahead of the ball | +0.0004 | -0.0013 to +0.0022 |
| ball's peak speed (last 1 s, whole window) and start speed | -0.0003 | -0.0014 to +0.0009 |
| forward passing lanes + control ahead of the ball | -0.0002 | -0.0018 to +0.0015 |

Every feature of these rows, and the byline distance and offside line, is now a feature class
in `features/` (`docs/methods/features.md`), rebuilt from these descriptions.

None helped. The 38 features are a local optimum: removing any group hurts, and adding
any group hurts or does nothing. An extra dimension that carries little information still
adds its noise to every distance.

### The duplicate defensive line

In the module's version of the features, the offside line (second-last defender, keeper
included) had the same mean (16.8 m) and standard deviation (14 m) as the deepest outfield
defender. Whenever the keeper is the deepest defender they are the same player, which is
nearly always. Dropping it: Δ +0.0002 (-0.0007 to +0.0012). Dropped.

## 6. Scaling and filling in

From the 38 features (Δ, positive = worse):

| change | Δ | 95% interval |
|---|---|---|
| clip z-scores at 2.5 | +0.0012 | +0.0003 to +0.0024 |
| clip at 3 | +0.0006 | -0.0003 to +0.0015 |
| clip at 4 | +0.0004 | -0.0000 to +0.0009 |
| median / IQR instead of mean / SD | +0.0032 | +0.0016 to +0.0050 |
| median / IQR, clipped at 3 | +0.0037 | +0.0017 to +0.0059 |
| undefined carrier features = +1 SD instead of the mean | +0.0007 | -0.0009 to +0.0023 |
| undefined carrier features = -1 SD | +0.0011 | -0.0003 to +0.0026 |

Partial whitening of the last-5-frame features (PCA, each component scaled by
(σ / mean σ)^-α): α = 0.25 +0.0680, 0.5 +0.0653, 1 (full whitening) +0.0513, against +0.0698
without. The first principal component holds 26% of the variance (then 14%, 8%, 8%, 6%).
It is "where on the pitch", and the many correlated location features give it extra weight
that the forecasts need.

Other metrics, on the 37 features (+0.0681): city-block distance +0.0685. Local scaling
(each candidate's distance divided by its own distance to its k-th neighbour, against
hubness): k = 10 +0.0660, 20 +0.0680, 50 +0.0668; with the square root of that distance,
+0.0678, +0.0684, +0.0684. No gain.

Adding the `ball` DTW distance (each divided by its median): weight 0.25 +0.0694,
weight 0.5 +0.0690, against +0.0681. Within noise.

## 7. Learned weights

One non-negative weight per feature (log-parametrised), fitted by Adam on a soft
k-nearest-neighbour forecast. Each candidate is weighted by softmax(-β d² / d²₂₀), where d²₂₀
is the query's squared distance to its 20th neighbour. The forecast is the weighted outcome
mix, and the loss is the summed Brier score of the three targets. Training used the training
matches only, with same-match candidates excluded, as in the protocol, and an L2 penalty on
the log-weights. It was evaluated with 5 folds of development matches.

**β matters.** With β = 1 the kernel averages about 1,170 effective neighbours (1 / Σa²), not
20. The fit then optimised a much smoother forecast than k = 20, and pushed a few weights
very high (goal distance 44, most advanced attacker 13, defenders goal-side 12), scoring +0.0659
against +0.0681 unweighted. β = 5 gives about 41 effective neighbours and β = 20 about 2.

| fit | mean gain |
|---|---|
| unweighted (37 features, last 5 frames) | +0.0681 |
| β = 5, 150 steps | +0.0680 |
| β = 15, 150 steps | +0.0671 |
| β = 10, 200 steps, 6 time blocks (222 features) | +0.0673 |

With a sensible β the fitted weights are within a factor of 3 of each other (0.25-0.7), and
nothing is gained. The top weights went to the lines, the most advanced attacker and goal
distance, the bottom to the carrier flag and the shooting-cone count.

## 8. Classifiers, and comparing predicted outcomes

### How good is a classifier on the same information?

Leave one match out within the development matches, on 148 summary features (the 37
per-frame features as means over the last 5 frames, last 25 frames, first 5 frames and
frames 50-75; columns with no defined value dropped):

| classifier | next action | possession end | final third | mean gain |
|---|---|---|---|---|
| gradient boosting, scikit-learn defaults (as D26) | 0.3686 | 0.5541 | 0.3537 | +0.0317 |
| gradient boosting, regularised (rate 0.03, 200 rounds, 15 leaves, ≥40 per leaf) | 0.3253 | 0.5010 | 0.3315 | +0.0713 |
| logistic regression, C = 0.1 (standardised, NaN = mean) | 0.3276 | 0.4945 | 0.3398 | +0.0699 |
| **logistic regression, C = 0.01** | **0.3226** | **0.4852** | **0.3351** | **+0.0762** |
| `end_state` (k = 20), for comparison | 0.3278 | 0.4897 | 0.3458 | +0.0694 |

Log-loss, logistic C = 0.01: 0.578 / 0.923 / 0.501. Default gradient boosting: 0.927 / 1.353 /
0.525, overconfident.

Two findings for the paper:

- **The D26 gradient-boosting baseline is weak because it is untuned.** With defaults it
  overfits (worse than the base rate on possession end). A regularised model is far
  better, so the current comparison flatters retrieval.
- **A well-regularised classifier beats every retrieval distance**, `end_state` included,
  on the development matches: +0.076 against +0.069. These C values were picked on the
  development matches, so +0.076 is slightly optimistic. Any tuned classifier baseline would
  need an inner split (D6, D26).

### Why retrieval has a ceiling at k = 20

The Brier score of a forecast q splits into the Brier score of the true outcome
probabilities p plus the squared error E‖q - p‖². With k = 20 precedents whose true
probabilities equal the query's, the outcome mix still has sampling error Σ p(1-p) / 20, which is 1/20 of
the irreducible Brier score. Taking that as about the best score seen (0.32, 0.48 and 0.33),
it is roughly 0.016 for next action, 0.024 for possession end and 0.017 for final third. A distance cannot remove that while k and the forecast rule are fixed
(D6). It can only choose precedents whose true probabilities are closer to the query's.

### Comparing situations by their predicted outcomes

Each situation was placed at its predicted class probabilities from a per-fold logistic
regression. Models were fitted on the other folds' development matches, on the data plus its
mirror images, and averaged over a situation and its mirror image so the embedding is
mirror-invariant. Neighbours were taken in that space:

| C | √p (Hellinger) | p |
|---|---|---|
| 0.003 | +0.0663 | +0.0665 |
| 0.01 | +0.0681 | +0.0669 |
| 0.03 | +0.0681 | +0.0671 |

That is no better than the unsupervised state features (+0.0681), which confirms the ceiling
above: knowing the outcome probabilities well does not get past the noise of 20 outcomes.
Adding it to the state distance (both divided by their median squared distance): λ = 0.25
+0.0717, 0.5 +0.0700, 1 +0.0704, 2 +0.0716, against +0.0698. That is about +0.002, at the
noise level. It was rejected: the precedents would then partly be chosen by a classifier
rather than by how alike the situations look, which is what precedent retrieval is for.

A distance that also used the *candidates'* labels could pick 20 precedents with exactly the
right outcome mix and remove the sampling noise. That would be a classifier posing as a
distance, so it was not tried.

## 9. The final design, and the one look at the test matches

The module (`end_state.py`) differs from the experiments in four ways. Team motion uses the
outfield centroids (from `multi_agent`) instead of all players. The scales are standard
deviations over all 50 matches, rounded to two significant figures, instead of over the
development matches. The duplicate offside line is gone. Undefined carrier features take the
mean over all 50 matches, rounded, instead of the development mean. On the development matches: experiment +0.0701, module with the offside line
+0.0696, final module (37 features) +0.0694. The module's `distances_to` agrees with the
experiment's matrix to 4e-14, and its per-pair and batched values are identical.

The test matches, scored once (leave one match out within them, k = 20):

| distance | next action | possession end | final third | mean gain |
|---|---|---|---|---|
| base rate | 0.3572 | 0.5041 | 0.5008 | |
| `interaction` | 0.3336 | 0.5080 | 0.3834 | +0.0457 |
| `multi_agent` | 0.3371 | 0.5067 | 0.3786 | +0.0466 |
| `ball` | 0.3350 | 0.5075 | 0.3687 | +0.0503 |
| **`end_state`** | **0.3195** | **0.4889** | **0.3542** | **+0.0665** |

- `end_state` minus `ball`: Δ -0.0162 (-0.0222 to -0.0111). On the development matches it was
  -0.0191 (-0.0242 to -0.0140). The difference is the expected optimism of choosing on the
  development matches.
- Log-loss on the test matches: `end_state` 0.614 / 0.974 / 0.524, `ball` 0.653 / 1.033 / 0.542,
  base rate 0.666 / 0.954 / 0.694.
- Mean gain on the test matches at k = 5, 10, 20, 40: +0.033, +0.054, +0.067, +0.071.

## 10. Checks of the final design

These were run on the 38-feature experiment version (+0.0701 on the development matches),
before it became the module.

- **Every k** (development, mean gain at k = 5 / 10 / 20 / 40): `end_state` +0.036 / +0.055 /
  +0.070 / +0.074; `ball` +0.017 / +0.037 / +0.050 / +0.056; `multi_agent` +0.013 / +0.038 /
  +0.048 / +0.055.
- **Without SoccerTrack** (D8; development matches without SoccerTrack, 21 matches): `end_state`
  +0.0660, `ball` +0.0482, `multi_agent` +0.0421, `interaction` +0.0424.
- **Every dataset and target.** Gain over the base rate for each dataset's queries
  (next action / possession end / final third):

  | queries from | `end_state` | `ball` |
  |---|---|---|
  | IDSSE | +0.035 / +0.029 / +0.183 | +0.024 / +0.007 / +0.157 |
  | Metrica | +0.018 / -0.003 / +0.119 | -0.002 / -0.044 / +0.065 |
  | PFF | +0.046 / +0.009 / +0.145 | +0.015 / -0.002 / +0.127 |
  | SoccerTrack | +0.032 / +0.026 / +0.165 | +0.016 / +0.006 / +0.152 |

## 11. A finding about the forecast rule: possession-end log-loss

At k = 20, every retrieval method's possession-end **log-loss is worse than the base
rate's**, and `end_state` is no exception: on the test matches 0.974 against 0.954, though its
Brier score (0.489 against 0.504) is better. At k = 40 it is 0.952, just better. Possession
end has two rare classes (foul won 5%, shot 10%). With 20 precedents and 1
pseudo-observation, a query with no foul among its precedents gets a foul probability of about
0.05 / 21 ≈ 0.002, and log-loss punishes that hard when a foul happens. That is a property
of the forecast's prior strength (D6, *default*), not of the distance. Any change to it
needs tuning on held-out matches.

## 12. The official evaluation

`stratalign evaluate` over all 50 matches, every method (D16 record
`2026-11-29_15-55-58_end-state`, commit e11ee07, run from a clean checkout so that no edit
during the run could reach it, 3,090 s). The full tables are in `end_state.md`. In brief:

- `end_state` k = 20 Brier: next action 0.3170, possession end 0.4903, final third 0.3503;
  mean gain +0.0694, against `ball` +0.0527, `multi_agent` +0.0520, gradient boosting
  +0.0551. The harness above computed exactly these values (to 4 decimals) from its matrix.
- Against `ball`: better on all three targets in Brier and log-loss, every interval below
  zero. Against gradient boosting: better on next action and possession end, level on final
  third. Without SoccerTrack: +0.0696, against `ball` +0.0496 and gradient boosting +0.0371.
- Every other method's `scores.csv` and `comparisons.csv` rows equal the previous record's
  byte for byte, in both runs.
- Over all 50 matches the gain (+0.0694) sits between the development (+0.0694) and the
  test (+0.0665) figures, as expected when half the queries were the development matches.

## 13. Speed

`end_state` became a one-frame `GroupedCostDistance` (commit 778034f) so that the feature
index and `stratalign benchmark` could use it. Its `distances_to` now runs on the DTW kernel
instead of numpy; `stratalign evaluate --methods end_state` then wrote `end_state` rows
byte-identical to the official record's, in both runs. Evaluating `end_state` alone takes
50 s on 14 workers.

The benchmark (`end_state.md`, "Speed at scale"): median query 1.8 / 3.1 / 13.3 ms at 10^4 /
10^5 / 10^6 situations on 12 threads, against 2.4 / 6.3 / 46.6 ms for `ball`, the fastest
DTW distance. The index is 296 MB at 10^6 against `ball`'s 2 GB. Building it takes 1,082 s,
because the features cost about 1 ms per situation. No candidate is really pruned: for one
frame the lower bound equals the distance, so a query is one brute-force pass.

The clustered index (`clustered_index.md`, merged from master during this work) also works
for `end_state` unchanged. A smoke run (Metrica + IDSSE seeds, 1,000 and 5,000 situations, 10
queries, every one checked against exhaustive search) gave identical results with both
indexes: median 1.5 / 1.8 ms clustered against 1.2 / 1.3 ms flat, on one thread. At this
size the tree's extra bookkeeping costs more than it saves. It was not benchmarked at 10^6.

## 14. Not done
- `end_state` is not in the live search (P4-c). See the open question in `decisions.md`.
- Ablations of `end_state` as evaluation methods (for example without the carrier group),
  which would put the section 5 ablation into the official protocol.
