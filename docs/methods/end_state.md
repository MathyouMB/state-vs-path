# End-state distance

Code: `src/distance_similarity_functions/end_state.py` (`EndStateDistance`). Evaluation
method: `end_state`.

Two situations are compared by how they *end*: where the ball and both teams are, how they
are moving and what the ball carrier faces, in the last 0.2 s of the window. Each situation
becomes one vector of 37 features. The distance is the Euclidean distance between the two
vectors, after each feature is divided by its spread over the corpus.

## Why the end of the window

The outcomes we forecast (D6) are decided *after* the window: the next action, how the
possession ends, whether the ball reaches the final third. The state just before that
point is what they depend on most. The other distances compare the whole 5 s path under
DTW, which gives the first second as much weight as the last. On the development matches
(below), matching only the last frames already did better than any DTW distance:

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

Every feature is averaged over the last `STATE_FRAMES` = 5 frames (0.2 s). Positions are in
canonical coordinates (the team in possession attacks +x, centre origin); the attacking
goal is at x = 52.5 m. Velocities are backward differences over `VELOCITY_LAG_FRAMES` = 5
frames (0.2 s, the interaction distance's lag), so the distance needs at least 10 frames.
Goalkeepers count as players everywhere except in the multi-agent shape features, which use
outfield players (`docs/methods/multi_agent.md`).

| Group | Features | Scale |
|---|---|---|
| ball | `ball_x`, `ball_y` | 24, 19 m |
| | `ball_velocity_x`, `ball_velocity_y`, `ball_speed` | 5.5, 6.1, 5.2 m/s |
| | `goal_distance`: ball to the centre of the goal | 22 m |
| | `goal_angle`: angle between the ball-to-goal line and the pitch's long axis (0 = straight on) | 0.29 rad |
| | `touchline_distance`: ball to the nearer touchline | 9.7 m |
| team shape | the 11 `multi_agent` team features (centroids, compactness, width, depth, deepest outfield defender) | 2.4-17 m |
| | `att_most_advanced_x`: the most advanced attacker | 15 m |
| team motion | `att_centroid_velocity_x/y`, `def_centroid_velocity_x/y` (outfield centroids) | 1.2-1.9 m/s |
| around the ball | `nearest_defender_distance`, `nearest_attacker_distance` | 5.2, 3.5 m |
| | `defenders_within_5m`, `defenders_within_10m`, `attackers_within_10m` | 0.75, 1.4, 0.98 |
| | `defenders_goal_side`, `attackers_ahead_of_ball`: players with x beyond the ball's | 2.8, 3.0 |
| | `defenders_in_shooting_cone`: defenders inside the angle between the posts, seen from the ball | 0.82 |
| ball carrier | `pressure`, `support_nearest`, `support_mean3`, `closing_speed` (`docs/methods/interaction.md`) | 5.1, 4.3, 4.3 m, 2.1 m/s |
| | `carrier_assigned`: share of the last frames with a carrier within 2 m of the ball | 0.48 |

The exact scales are in `FEATURES`.

**Scales.** Each scale is the feature's standard deviation over the situations of the
evaluation corpus (all 50 matches, 5,831 situations), rounded to two significant figures.
This uses no outcome labels. Dividing by the standard deviation gives every feature the same
spread, so the Euclidean distance counts each feature equally. Equal weights were not a
starting guess left untested: learned weights gained nothing (below).

**Undefined carrier features.** In a frame with no carrier, pressure, support and closing
speed are undefined (`interaction.md`). Each is averaged over the frames where it is
defined. If no carrier is assigned in any of the last 5 frames (47% of situations), each takes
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
interpolated. The evaluation corpus already guarantees this (`evaluation.corpus`).

## How it was developed (D6: no tuning on test matches)

The features and every setting were chosen on **development** matches only, half of the
corpus's matches in each dataset, drawn at random (seed 2026):

- **Development** (26 matches, 2,975 situations): Metrica Sample_Game_2; IDSSE J03WMX, J03WN1,
  J03WOY, J03WQQ; PFF 10513, 10517, 3813, 3815, 3817, 3818, 3819, 3821, 3829, 3834, 3836,
  3841, 3842, 3845, 3849, 3858; SoccerTrack 118576, 118577, 128057, 128058, 132877.
- **Test** (24 matches, 2,856 situations): Metrica Sample_Game_1; IDSSE J03WOH, J03WPY,
  J03WR9; PFF 10505, 10510, 10512, 10515, 3816, 3823, 3824, 3828, 3831, 3832, 3837, 3838,
  3839, 3854, 3859; SoccerTrack 117092, 117093, 118575, 118578, 132831.

Every experiment ran the D6 protocol inside the development matches (leave one match out,
k = 20, shrinkage toward the held-out base rate). It used a copy of the protocol over
precomputed distance matrices that reproduces `stratalign evaluate`'s `scores.csv` to 6
decimals. The test matches were scored once, with the final design:

| distance (leave one match out within the test matches, k = 20) | next action | possession end | final third | mean Brier gain |
|---|---|---|---|---|
| base rate | 0.3572 | 0.5041 | 0.5008 | |
| `interaction` | 0.3336 | 0.5080 | 0.3834 | +0.046 |
| `multi_agent` | 0.3371 | 0.5067 | 0.3786 | +0.047 |
| `ball` | 0.3350 | 0.5075 | 0.3687 | +0.050 |
| **`end_state`** | **0.3195** | **0.4889** | **0.3542** | **+0.067** |

On the test matches `end_state` minus `ball` is -0.016 in mean Brier score (95% interval
-0.022 to -0.011, bootstrap over matches), and log-loss is lower on all three targets.
On the development matches the difference was -0.019 (-0.024 to -0.014). The smaller test
figure is the expected optimism of choosing a design on the development matches.

`stratalign evaluate` reports leave one match out over all 50 matches, so the development
matches are queries there too. Their design was chosen on their own labels, so read the
test-match figures above as the clean estimate.

### What else was tried, on the development matches

Gains are differences in mean Brier score against the design at that point (negative is
better). The noise level is about +-0.0015 (bootstrap over matches).

- **Which feature groups count.** Dropping any one group made the distance worse (for
  the counts and goal geometry, within the noise): team motion +0.005, the carrier group +0.004, the defensive and attacking lines +0.003, ball
  motion +0.003, team positions +0.003, team shape +0.002, the counts around the ball +0.002,
  the touchline +0.002, ball position +0.002, goal geometry +0.001, nearest players +0.001.
  The carrier group (pressure, support, closing speed) helps here, though it did not
  help inside the 5 s DTW (`interaction` against its ablations).
- **More features made it worse.** One group at a time: ball velocity over 1 s (+0.003),
  the carrier's own velocity (+0.003), team centroid velocity over 1 s (+0.002), mean player
  speed per team (+0.002), the nearest defender's position relative to the ball (+0.002),
  open passing lanes (+0.002), Voronoi space control in the attacking third, the box, near
  the ball and ahead of it (+0.002), the 2nd and 3rd nearest defenders (+0.001), the ball's
  start state (+0.001), ball progress over the window (+0.001), players in the box (+0.0005),
  the ball's peak speed (0.000). None helped. An extra dimension that carries little
  information still adds its noise to every distance.
- **A second copy of the defensive line.** The offside line (the second-last defender,
  goalkeeper included) is the deepest outfield defender whenever the goalkeeper is deepest,
  which is nearly always. Keeping both made no difference (+0.0002), so it was dropped.
- **Time.** The last frame alone: +0.003. The last 0.4 s: +0.003. Adding block means of
  the last 1 s, the middle second or the first 0.2 s at weights 0.1-0.5: between +0.0005
  and +0.005. Adding the `ball` DTW distance at weight 0.25-0.5: -0.001 (noise).
- **Learned weights.** One weight per feature, fitted per fold by gradient descent on a
  soft k-nearest-neighbour Brier score (training matches only, same-match candidates left
  out, kernel sharpness set so about 20 neighbours count): 0.000 to +0.002. The fitted
  weights were close to equal.
- **Distance between predicted outcomes.** Each situation was placed at a logistic
  regression's predicted class probabilities (fitted per fold on training matches), and
  neighbours were taken in that space: 0.000 to +0.002, no better than the state
  features. Adding it to the state distance: -0.002, about the noise level, and the neighbours would then partly be
  chosen by a classifier rather than by how alike situations look. With k fixed at 20, the
  neighbours' outcome noise dominates, so a supervised embedding has little to gain.
- **Scaling.** Median and interquartile range instead of mean and standard deviation:
  +0.003. Clipping standardised values at 2.5-4: +0.0004 to +0.001. Whitening
  (decorrelating the features): +0.002 to +0.019, worse the more fully it whitens. The many correlated
  "where on the pitch" features earn their combined weight.
- **Other metrics.** City-block distance: no difference. Local scaling of each candidate's
  distance by its own k-th neighbour distance (hubness reduction): no gain.

### Checks

These were run on the development version, which also had the offside line and full-team
centroids for team motion; it scored +0.070 against the final +0.069 on the development
matches.

- **Not a dataset fingerprint.** SoccerTrack's outcome mix differs from the other
  datasets' (92% of its next actions are passes, against about 72%), so a distance that
  grouped situations by dataset would gain for the wrong reason. The share of neighbours
  from the query's own dataset is about the same as for the DTW distances, and close to
  each dataset's share of the corpus (development matches: PFF 0.59, SoccerTrack 0.28,
  IDSSE 0.15, against shares of 0.53, 0.27 and 0.15). Taking 20 random situations from
  the query's own dataset instead scores below the base rate.
- **Every dataset, every target.** On the development matches `end_state` beats `ball` on
  each of the four datasets and each target, and without SoccerTrack (D8): +0.066
  against +0.048.
- **Every k.** Development matches, mean Brier gain at k = 5, 10, 20, 40: `end_state` +0.036,
  +0.055, +0.070, +0.074; `ball` +0.017, +0.037, +0.050, +0.056.

## Cost

A situation's features take about 1 ms (5.7 s for the 5,831 situations on one core), and a
query is one vectorised Euclidean distance to every candidate's 37 numbers. It has no lower
bound, so `--retriever cascade` scores it by brute force. It is not in the live search
(`precedent_search`), whose `FeatureIndex` compares per-frame features under DTW and cuts
them to a prefix. A prefix's end state would need an index of its own.

## Limits

- It looks at the last 0.2 s only (plus 0.2 s of history for velocities), so two situations
  that arrived at the same state by different routes are the same to it. On these targets
  that costs nothing measurable, but it is a different notion of a "similar situation" from
  the DTW distances'.
- The scales come from this corpus. A different corpus would give slightly different
  scales, and so slightly different neighbours.
