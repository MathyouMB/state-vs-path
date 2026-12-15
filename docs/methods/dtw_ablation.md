# The DTW feature ablation: the best distance along a DTW path

Which of the feature groups in `features/` (`features.md`) make the best distance that
compares two situations along a DTW path, as `ball`, `multi_agent` and `interaction` do? Run on
2026-12-15, on the 42 development matches (D39), as configs (D53).

Its answer, `dtw_best` ([`dtw_ablation/dtw_best.json`](dtw_ablation/dtw_best.json)):

| | |
|---|---|
| groups | `ball_position`, `ball_motion`, `space_control`, `team_motion`, `relative_lines`, weight 1 each |
| scales | each feature's physical scale (`features.md`) |
| time | DTW, band 25 frames (1 s), every frame of the 5 s |
| frame cost | weighted RMS |
| mean gain | **+0.0647**, against `ball` +0.0549, `multi_agent` +0.0525, `interaction` +0.0495 |

Every config the ablation ran is in [`dtw_ablation/configs/`](dtw_ablation/configs), one file
per run, with its scores in [`dtw_ablation/results.csv`](dtw_ablation/results.csv). Any of
them reruns with `stratalign evaluate --matches development --distance-specs FILE`.

## Protocol

- **Matches:** the 42 development matches only (4,507 situations, D39), leave one match out
  within them. No test match was looked at.
- **Score:** as in `end_state_development.md`, the *mean gain*: the base rate's multi-class Brier
  score minus the distance's, averaged over the three D6 targets, at k = 20. Higher is better.
  A **Δ** is a difference in mean Brier score between two distances (negative: the first is
  better), with a 95% interval from resampling matches (2,000 resamples).
- **Noise:** such a Δ between two similar distances has an interval of about ±0.0015
  (`end_state_development.md`, section 1).
- **Configs:** every group at weight 1 and its features at their physical scales, DTW with the
  default band of 10 frames (0.4 s) over the whole 5 s, weighted-RMS frame cost, unless a stage
  below changes one of them.
- **Ranking:** a copy of `evaluate`'s ranking (`rank_all` with the config, cascade retriever), and
  `evaluate`'s own `forecast_all` for the scores. On `multi_agent` it reproduced D48's record
  (`2026-12-13_22-52-10_grid-full-dtw`) exactly: next action 0.36032, possession end 0.51089,
  final third 0.36665 at k = 20. The scripts were throwaway; the configs and scores are kept.
- **Prepared corpus:** `outputs/corpus` as prepared on 2026-12-01, not re-prepared from today's
  master (D49 asks for that before a paper run).

## 1. One group at a time

Each group alone. The groups that can be undefined in some frames (the carrier and velocity
groups, `space_control`) and `carrier_status` cannot be a DTW distance alone (section 6), so
they were scored only beside `ball_position`, in section 2.

| group alone | mean gain | next action | possession end | final third |
|---|---|---|---|---|
| `pitch_context` | +0.0532 | +0.0176 | +0.0037 | +0.1385 |
| `ball_position` | +0.0527 | +0.0177 | +0.0029 | +0.1376 |
| `byline` | +0.0489 | +0.0099 | -0.0025 | +0.1394 |
| `ball_progress` | +0.0456 | +0.0085 | -0.0067 | +0.1350 |
| `defensive_line` | +0.0445 | +0.0102 | -0.0066 | +0.1299 |
| `offside_line` | +0.0444 | +0.0102 | -0.0068 | +0.1298 |
| `team_centroids` | +0.0410 | +0.0122 | -0.0066 | +0.1174 |
| `relative_lines` | +0.0406 | +0.0181 | -0.0027 | +0.1064 |
| `attacking_line` | +0.0396 | +0.0069 | -0.0114 | +0.1233 |
| `box_presence` | +0.0299 | -0.0053 | -0.0179 | +0.1128 |
| `around_ball_context` | +0.0265 | +0.0195 | -0.0016 | +0.0618 |
| `passing_lanes` | +0.0145 | +0.0101 | -0.0071 | +0.0406 |
| `team_extent` | +0.0105 | +0.0094 | -0.0093 | +0.0313 |
| `team_compactness` | +0.0075 | +0.0061 | -0.0108 | +0.0272 |
| `nearest_defender_position` | -0.0022 | -0.0005 | -0.0118 | +0.0057 |
| `nearest_defenders` | -0.0112 | -0.0092 | -0.0209 | -0.0037 |

As for `end_state` (`end_state_development.md`, section 5), "where on the pitch" carries nearly
everything alone, and nearly all of it on final third.

## 2. Forward selection

From `ball_position`, each round added every other group in turn and kept the best, until the
best addition gained less than 0.0005.

| round | added | mean gain | next best addition |
|---|---|---|---|
| start | `ball_position` | +0.0527 | |
| 1 | `ball_motion` | +0.0568 | `team_motion` +0.0563, `team_compactness` +0.0560 |
| 2 | `space_control` | +0.0603 | `team_extent` +0.0598, `team_compactness` +0.0593 |
| 3 | `team_motion` | +0.0633 | `player_speed` +0.0616, `closing_speed` +0.0615 |
| 4 | `relative_lines` | +0.0639 | `closing_speed`, `team_compactness`, `player_speed` +0.0634 |
| 5 | (`player_speed`, +0.0641: stopped) | | `closing_speed` +0.0639 |

- **The rounds' best additions are about movement and space**, not about position: the ball's
  velocity, Voronoi control, the team centroids' velocities. Every "where on the pitch" group
  (`pitch_context`, the lines, `byline`) adds nothing once `ball_position` is in.
- **The carrier groups do not help.** `defensive_pressure`, `offensive_support`,
  `closing_speed`, `carrier_motion` and the carrier flag were never a round's best, and
  `carrier_status` (the flag) was among the worst in every round. This is what
  `end_state_development.md` found along a 5 s alignment.
- **Some groups hurt in every round:** `nearest_defenders`, `ball_start`, `ball_peak_speed` and
  `nearest_defender_position`.
- Round 1's top six additions were within 0.0015 of each other, so the path forward selection took
  is one of several near-equal ones.

## 3. Dropping, weighting and the band

From round 4's five groups (+0.0639):

| change | mean gain |
|---|---|
| none | +0.0639 |
| without `ball_position` | +0.0575 |
| without `team_motion` | +0.0591 |
| without `space_control` | +0.0595 |
| without `ball_motion` | +0.0617 |
| without `relative_lines` | +0.0633 |
| one group's weight ×0.5 or ×2 (10 configs) | +0.0618 to +0.0637 |
| band 0 (frame t with frame t, no DTW) | +0.0614 |
| band 5 (0.2 s) | +0.0627 |
| band 10 (0.4 s, the default) | +0.0639 |
| **band 25 (1 s)** | **+0.0647** |
| band 50 (2 s) | +0.0651 |
| band 125 (the whole 5 s) | +0.0651 |

- Every group is needed; `relative_lines` least.
- No weight change helped, so the groups keep weight 1.
- **The band matters here**, unlike for the named distances (D47: `multi_agent` and
  `interaction` scored the same with and without DTW). The gain rises with the band up to 1 s and
  is flat after it. Band 25 was kept: 50 and 125 gain under 0.0005 more and cost 2x and 3.6x the
  ranking time (215 s and 391 s against 133 s; band 10 took 74 s and band 0 46 s, on 14
  workers, with `space_control`'s features computed once beforehand).

## 4. Is it better? The match bootstrap

`dtw_best` against each, Δ in mean Brier score (negative: `dtw_best` better):

| against | its mean gain | Δ | 95% interval |
|---|---|---|---|
| `ball` | +0.0549 | -0.0098 | -0.0135 to -0.0059 |
| `multi_agent` | +0.0525 | -0.0123 | -0.0152 to -0.0098 |
| `interaction` | +0.0495 | -0.0152 | -0.0183 to -0.0121 |
| `dtw_best` with band 0 | +0.0614 | -0.0033 | -0.0051 to -0.0018 |
| `dtw_best` with band 10 | +0.0639 | -0.0009 | -0.0022 to +0.0004 |
| `dtw_best` without `relative_lines` | +0.0636 | -0.0011 | -0.0025 to +0.0002 |

- `dtw_best` is better than every named DTW distance, on all three targets, and the intervals
  are far from zero. Against `ball`: next action +0.0308 against +0.0195, possession end +0.0122
  against +0.0028, final third +0.1513 against +0.1426.
- Its alignment is worth something: the same features frame by frame (band 0) are clearly worse.
- `relative_lines` and the wider band (25 over 10) are each within the noise. The selection
  rules kept them; a simpler `dtw_best` without `relative_lines` and with band 10 is as good as
  far as these matches can tell.
- **It is not better than `end_state`.** On the same matches `end_state` scores +0.0697 (D48's
  record `2026-12-13_22-52-10_grid-full-dtw`), and the last frame of `interaction` +0.0636
  (D47). Comparing the path closes most, not all, of the gap to comparing the end state.
- These numbers chose `dtw_best`, so they are optimistic for it, as `end_state`'s development
  numbers were (`end_state_development.md`, section 9). The test matches are its unbiased check.

## 5. The official evaluation

`stratalign evaluate --matches development --methods ball --distance-specs dtw_best.json
--classifiers --retriever cascade`, record `outputs/evaluations/2026-12-15_05-15-46_dtw-best`
(the worktree uncommitted, as recorded). It gave the harness's scores exactly (k = 20 Brier:
next action 0.35207, possession end 0.50040, final third 0.34856), and `ball`'s equal D48's.

| | k = 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| `dtw_best` | +0.0284 | +0.0528 | +0.0647 | +0.0688 |
| `ball` | +0.0207 | +0.0420 | +0.0549 | +0.0608 |
| `dtw_best`, without SoccerTrack (D8, 37 matches) | +0.0264 | +0.0508 | +0.0624 | +0.0692 |
| `ball`, without SoccerTrack | +0.0203 | +0.0404 | +0.0531 | +0.0605 |

- **Every k and both corpora:** `dtw_best` is ahead of `ball` at every k, with and without
  SoccerTrack.
- **Against `ball`, k = 20 (Δ Brier, 95% interval):** next action -0.0113 (-0.0169 to -0.0058),
  possession end -0.0094 (-0.0150 to -0.0038), final third -0.0087 (-0.0154 to -0.0023). Without
  SoccerTrack: -0.0110, -0.0093 and -0.0076, every interval below zero.
- **Log-loss** is better than `ball`'s on every target (possession end's interval crosses zero), but
  on possession end it is still worse than the base rate's (Δ +0.0332), as every retrieval
  method's is at k = 20 (`end_state_development.md`, section 11).
- **Ranking took 449 s** (346 s without SoccerTrack) on 14 workers, against 74-133 s in the
  ablation: here every worker computes the Voronoi control for every situation itself.

## 6. What the ablation found in the code

Three configs failed before they could be scored. PR #260 fixes the first two; the third is
recorded here:

- **`attacking_control_ahead_of_ball` was NaN while it said it was always defined.** With the
  ball beyond the last 1 m cell (on the goal line), nothing is ahead of it, so the share is 0/0.
  A DTW distance then compared NaN, and `space_control` as a group gave a NaN distance in 22 of
  the 4,507 situations. The feature is now `always_defined = False`, so its group drops out of a
  frame pair's cost where it is undefined, as the carrier groups do. It was the only such feature:
  every feature was computed on every development situation and none other was ever NaN while
  claiming to be defined. The rankings in this write-up were made with the fix. No named distance
  uses the feature, so no recorded result changes.
- **A ball-position distance with the carrier flag was given no possessing team.** A spec reading
  only the ball position needs only the ball (`DistanceSpec.tracking`), but the flag needs the
  players to find a carrier. A spec with a flag now always needs the players. No named distance
  has a flag without player features, so no recorded result changes.
- **Not fixed, recorded:** a DTW config whose groups can all be undefined (for example
  `ball_motion` alone) divides by zero in the kernel where no group is defined in either frame,
  and a DTW config whose only group is `carrier_status` is rejected as having no groups, because
  that group becomes the flag. Both are configs nobody would choose, but each fails late or
  obscurely rather than with a clear error when the config is read.

## 7. In the state-versus-path grid

`dtw_best`'s features in the four cells of D47's grid, defined as in D48's records
(`outputs/evaluations/2026-12-13_*_grid-*`): full DTW (0.4 s band, every frame), full aligned (band
0), the last 1 s (band 0, the last 25 frames) and the last frame (band 0, the last frame). The
other rows are those records' k = 20 scores; the harness reproduced `end_state` (+0.0697) and
`interaction` at the last frame (+0.0636) exactly. The configs are in
[`dtw_ablation/configs/grid/`](dtw_ablation/configs/grid).

| | full DTW | full aligned | last 1 s | last frame |
|---|---|---|---|---|
| `ball` | +0.0549 | +0.0541 | +0.0546 | +0.0593 |
| `multi_agent` | +0.0525 | +0.0523 | +0.0583 | +0.0632 |
| `interaction` | +0.0495 | +0.0484 | +0.0587 | +0.0636 |
| **`dtw_best`** | **+0.0639** (+0.0647 with its 1 s band) | **+0.0614** | **+0.0695** | **+0.0722** |
| `end_state` (reference) | | | | +0.0697 |

Per target, `dtw_best` at the last frame: next action +0.0432, possession end +0.0138, final third
+0.1596 (`end_state`: +0.0389, +0.0138, +0.1564).

- **`dtw_best` is the best row in every column**, and its gain grows from the full window to the last
  frame as every other row's does: state beats path for these features too (D47).
- **At the last frame it reaches `end_state`.** `dtw_best`'s last frame against `end_state`: Δ
  -0.0025 (-0.0064 to +0.0010), level within the noise, with 16 features at one frame against
  `end_state`'s 37 averaged over five. Against `interaction` at the last frame: Δ -0.0086 (-0.0125 to
  -0.0048).
- **Within `dtw_best`, the last frame beats the full path:** Δ -0.0075 (-0.0123 to -0.0028) against
  the full DTW with its 1 s band, and -0.0028 (-0.0061 to +0.0005) against the last 1 s.
- **Not chosen for it.** The features were selected along the full 5 s with DTW (sections 2-3), not
  at the last frame, so the last-frame cell was not what the selection optimised. All of it is on the
  development matches that chose the features, so all of it is optimistic for `dtw_best`.

## Not done

- Scored on the test matches, or over all 83 matches (D49).
- `dtw_best` is a config, not a named method: whether it becomes one (in `NAMED_CONFIGS`, the live
  search and the benchmark) is the open question in `docs/decisions.md`.
- Its speed at scale (`stratalign benchmark`): its features are slower than `multi_agent`'s
  (Voronoi control, about 65 ms per 5 s situation), and its lower bound is the variable-weight one,
  because `space_control`, `ball_motion` and `team_motion` can be undefined.
- Fitted scales (corpus spreads, as `end_state` uses) instead of physical ones, and backward
  selection from all groups.
