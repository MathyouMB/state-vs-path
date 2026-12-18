# E4 correction: a strict single-frame state (configuration A)

E4's configuration A, the *current state*, was supposed to use only what the final frame shows.
It did not:

- **It allowed motion.** The five current-motion groups need the 0.2 s of frames before the
  final frame.
- **It computed features from the whole 5 s.** Goalkeepers were found from the whole
  situation, so the frames before the final one could change the team-shape values at it.

This correction re-runs A as a strict single-frame state. It changes nothing in
[`../e4-no-a-correction/`](../e4-no-a-correction/README.md), E4 as it was first run: B
(history-augmented state), C (full trajectory) and all E4 result files are kept as they were.
[`../README.md`](../README.md) summarises E4 with the correction.

The method is pre-registered in [`PROTOCOL.md`](PROTOCOL.md) (D60). The commits came in this
order:

1. **`dbe8fcf`:** the protocol and code, before any corrected configuration was scored.
2. **`32fde66`:** the development results.
3. **`f6250e2`:** `frozen.json`, before any test match was scored.
4. The test results.

## In short

1. **The flaw was real but small in the data.** The main difference between E4's A and the
   corrected A is the motion groups; the goalkeeper choice barely matters.
   - Only 4 of the 19 instantaneous groups read the goalkeepers: `team_centroids`,
     `team_compactness`, `team_extent` and `defensive_line`.
   - Their final-frame values changed in 24 of 3,703 development situations (0.6%).
   - Every other group is computed frame by frame, and its value did not change in any situation.
   - On the test matches, computing the full 19-group state from the final frame alone instead of
     from the whole situation changes the macro Brier skill by +0.0001.
2. **The strict state selects `ball_position` + `around_ball_context` + `pitch_context`.**
   - It starts from ball position alone. `around_ball_context` (+0.0162) comes first in both E4's
     A and the corrected A.
   - With `team_motion` no longer allowed, `pitch_context` comes second (+0.0063, interval
     +0.0008 to +0.0121).
   - Selection then stops: the next candidate, `space_control`, has a gain of −0.0018, with an
     interval through zero.
3. **On the 36 test matches, the strict state beats every baseline.** Its macro Brier skill is
   0.1324. In the table, the first number is the difference in macro Brier skill and the brackets
   hold its 95% interval across matches:

   | Compared with | Difference | Wins on |
   |---|---|---|
   | the original ball method | +0.037 [+0.026, +0.047] | Brier on all three targets |
   | ball-only at the last frame | +0.027 [+0.020, +0.033] | next action and final-third entry |
   | the original multi-agent composition | +0.037 [+0.027, +0.046] | all three targets |
   | play2vec | +0.069 [+0.057, +0.080] | all three targets |
   | E4's selected trajectory (C) | +0.023 [+0.013, +0.034] | all three targets |
   | all 19 instantaneous groups | +0.003 [−0.010, +0.015] | a tie |

4. **The state beats the trajectory, whatever the features.** The same three groups do better
   at the final frame than along the 5 s trajectory with DTW: +0.025 [+0.017, +0.033], with
   better Brier on all three targets. The comparison comes out the same way for all 19 groups
   (+0.029), the original multi-agent composition (+0.033) and E4's selection (+0.032).
5. **Motion helps the state, history does not.** These rows add groups to the strict selection,
   still comparing the final frame:

   | Added | Difference | Mostly through |
   |---|---|---|
   | `team_motion` | +0.011 [+0.005, +0.017] | possession end |
   | `carrier_motion` | +0.010 [+0.002, +0.017] | possession end |
   | `ball_motion` | +0.009 [+0.002, +0.017] | next action |
   | all five motion groups | +0.008 [−0.000, +0.018] | not clearly |
   | the five historical summaries | −0.003 [−0.011, +0.005] | no gain |

   E4's selected B, which is `ball_position` + `around_ball_context` + `team_motion`, beats the
   strict state by 0.009 [0.002, 0.016]. Its gain is in log-loss on next action and possession
   end.

**What this changes in E4's conclusions:**
- **The state beats the trajectory:** this holds for a strict single-frame state.
- **Historical summaries add nothing:** this holds.
- **E4's A equalled B:** this needs correcting. That was because E4's A could already use
  motion. A state with no information from before its frame is weaker. The best
  representation is a current state with a short motion term: the final frame plus 0.2 s of
  velocity, still compared at one frame without DTW.

These results measure how well each representation forecasts outcomes (predictive validity).
They do not measure tactical similarity as a coach would judge it.

## Setup

E4's own setup applies unchanged
([`../e4-no-a-correction/README.md`](../e4-no-a-correction/README.md#setup)):

| Setting | Value |
|---|---|
| Matches | 73, split into 37 development (3,703 situations) and 36 test (3,712 situations) |
| Distance | weighted RMS, every group at weight 1, each feature at its physical scale |
| Retrieval and scoring | k = 20, prior strength 1, leave one match out |
| Selection score | macro Brier skill |
| Selection rule | a gain of at least 0.001, with a match-level 95% interval above zero |
| Intervals | match-level paired bootstrap, 2,000 resamples, seed 0 |

What the correction changes:

| | E4's A: current state | Corrected A: instantaneous state |
|---|---|---|
| Name in code | `current_state` | `instantaneous_state` |
| Eligible groups | instantaneous + current motion (24) | instantaneous only (19) |
| Features computed from | the whole 5 s situation | the final frame alone |
| Goalkeepers | the deepest players on average over the situation | the deepest players in the final frame |
| Compared | the final frame, without DTW | the final frame, without DTW |
| Config `time` | `{"kind": "dtw", "band_frames": 0, "last_frames": 1}` | the same, plus `"feature_frames": 1` |
| Config key | `last_frame_<digest>` | `final_frame_<digest>` |

Three things guarantee that nothing before the final frame is read:

- **The distance platform** cuts each situation to its last frame before any feature is computed
  (`Dtw.feature_frames`).
- **Motion and history cannot leak in.** A velocity or summary cannot be computed from one frame,
  and their groups are ineligible anyway.
- **Tests check it.** For all 19 groups, they rewrite or remove the frames before the final one
  (with a defender and an attacker standing behind their own keepers in every earlier frame), and
  check that the final-frame values do not change. They also show that E4's whole-situation
  computation does change for the four goalkeeper-dependent groups.

## Reproduce

From the repository root, at this folder's final commit:

```bash
# 1. The 73-match corpus (as in E1; skip if already prepared)
uv run stratalign prepare --datasets metrica idsse pff --out outputs/experiments/corpus

# 2. E4a-E4c for the corrected A on the development matches (~25 min)
uv run stratalign feature-ablation develop --configurations instantaneous_state \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4-a-correction \
  --cache-dir outputs/experiments/e4_a_correction_cache --workers 14

# 3. Freeze with E4's frozen B and C, then E4d on the test matches (~10 min)
uv run stratalign feature-ablation freeze --plan a_correction \
  --results-dir outputs/experiments/e4-a-correction \
  --e4-results-dir experiments/e4/e4-no-a-correction/results
uv run stratalign feature-ablation benchmark \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4-a-correction \
  --cache-dir outputs/experiments/e4_a_correction_cache --workers 14

# 4. Figures: the corrected A beside E4's own B and C
uv run stratalign feature-ablation figures --plan a_correction \
  --results-dir outputs/experiments/e4-a-correction \
  --e4-results-dir experiments/e4/e4-no-a-correction/results
```

- **Reusing E4's test scores.** For this run, E4's cached test scores were copied into the new
  cache (`outputs/experiments/e4_cache/test` to `.../e4_a_correction_cache/test`). This covers
  E4's selected B and C, the original multi-agent composition and ball-only along the trajectory.
  - It saves time only. With an empty cache, `benchmark` scores those configs again; scoring is
    deterministic, so the values should be the same.
  - A cached score is used only for an identical config key, and the comparisons check that both
    sides cover the same situations.
- **Writing into this folder.** Pass `--results-dir experiments/e4/e4-a-correction/results` in
  steps 2 to 4 to write here instead of under `outputs/`, overwriting the committed results.
- **The `plan` field.** It reads `"e4"` in the development `run_*.json`: `--plan` only affects
  `freeze`, `benchmark` and `figures`, so `develop` records its default.

## Files

| Path | What it holds |
|---|---|
| `PROTOCOL.md` | the pre-registered correction, including the code audit |
| `results/development/instantaneous_state/feature_audit.csv` | for each of the 48 features, the development situations whose final-frame value differs between whole-situation and final-frame computation, and the largest difference |
| `results/development/instantaneous_state/trials.csv`, `references.csv`, `selection.json`, `candidates.csv` | E4a, E4b and E4c, in E4's formats |
| `results/development/run_instantaneous_state.json` | the development run's commit, versions, population and timing |
| `results/frozen.json` | the corrected selection, E4's B and C (with E4's freeze commit `4bd679f`), and E4d's 33 entries |
| `results/test/benchmark.csv`, `comparisons.csv`, `run.json` | E4d: every row on every target, and the 30 planned comparisons with match-level intervals |
| `results/configs/` | every config scored, as `stratalign spec` JSON (`final_frame_*`, plus the `last_frame_*` and `trajectory_*` rows of E4d) |
| `results/figures/` | E4a, E4b and E4c with the corrected A beside E4's B and C, as `.png` and `.pdf` |
| `logs/` | the development and test runs' output |

## The audit

Every feature implementation was read for anything that looks beyond the final frame (see
[`PROTOCOL.md`](PROTOCOL.md#2-the-audit-what-a-final-frame-value-may-read)). What it found:

- **All 19 groups classed as instantaneous are, if computed from one frame.**
- **The five current-motion groups were wrongly allowed into E4's A.** Each takes a backward
  difference over 5 frames.
- **The goalkeepers were the indirect dependency.**
  - A keeper is the player with the most extreme x, averaged over the frames the features are
    computed from.
  - The four groups built on outfield players (`team_centroids`, `team_compactness`,
    `team_extent`, `defensive_line`) therefore depended on earlier frames.
  - E4's protocol had judged this harmless at the last frame, which was wrong.
- **None of the other shared steps depend on earlier frames.** These are the players included
  (situations with partly observed players are excluded, so the rest are observed in every
  frame), the ball carrier (decided frame by frame), nearest players, passing lanes and Voronoi
  control.

How much the goalkeeper choice mattered, on the development matches (`feature_audit.csv`):

| Features | Situations that differ | Largest difference |
|---|---|---|
| attacking centroid x, y; compactness; depth | 22 of 3,703 | 8.1 m (depth) |
| defending centroid x, y; compactness; depth; deepest outfield x | 2 of 3,703 | 0.8 m |
| the other 39 features, team widths included | 0 | 0 |

## E4a: tactical categories (development, corrected A)

The macro Brier skill gain, with its match-level 95% interval. Three categories have no
instantaneous group and are recorded as ineligible, not as zero: ball dynamics, team dynamics
and historical context.

| Category (eligible groups) | Standalone | Additive (ball + category) | Removal (19 − category) |
|---|---|---|---|
| ball positioning (3) | 0.1249 | +0.0012 [−0.0025, +0.0051] | **+0.0113** [+0.0064, +0.0160] |
| team shape (3) | 0.0930 | **+0.0122** [+0.0018, +0.0225] | +0.0018 [−0.0018, +0.0051] |
| tactical positioning (5) | 0.1116 | +0.0052 [−0.0062, +0.0155] | +0.0031 [−0.0015, +0.0072] |
| local interactions (6 of 8) | 0.0337 | *−0.0157* [−0.0292, −0.0022] | +0.0054 [−0.0010, +0.0120] |
| space and opportunities (2) | 0.1081 | +0.0133 [−0.0010, +0.0255] | **+0.0058** [+0.0024, +0.0090] |

**Bold** marks an interval above zero and *italic* one below. Added together to ball position,
the six local-interaction groups still hurt, as in E4. The figures are
`results/figures/e4a_*`.

## E4b: feature groups (development, corrected A)

- **Additive, nearly the same as in E4's A.** For a group the two versions share, ball + group
  differs only by the goalkeeper rule, which moves no contribution by more than 0.0002.
  - **Above zero:** `around_ball_context` +0.0162, `team_compactness` +0.0141,
    `space_control` +0.0133, `team_extent` +0.0123, `team_centroids` +0.0118 and
    `relative_lines` +0.0073.
  - **Below zero:** `offensive_support` −0.0079, `defensive_pressure` −0.0052.
- **Removal, different from E4's A**, because the full representation is now 19 groups, not 24.
  - **Removing these hurts** (interval above zero): `carrier_status` +0.0072, `passing_lanes`
    +0.0047, `ball_position` +0.0043 and `nearest_defenders` +0.0041.
  - **No removal helps.** In E4's A, removing four local groups did.
- **Unsupported standalones (N/A):**
  - `carrier_status`, because the flag alone is no distance.
  - `defensive_pressure` and `offensive_support`, undefined without a carrier in 1,922
    situations.
  - `space_control`, for 8 situations with the ball beyond the last control cell.

The heatmaps are `results/figures/e4b_{standalone,additive,removal}_{brier,log_loss}.png`. They
show the corrected A beside E4's B and C, and mark the motion and historical groups ineligible
in A.

## E4c: forward selection (development)

| Iteration | Corrected A | E4's A, for reference |
|---|---|---|
| start | `ball_position` 0.1237 | `ball_position` 0.1237 |
| 1 | + `around_ball_context` **+0.0162** [+0.0039, +0.0280] | the same |
| 2 | + `pitch_context` **+0.0063** [+0.0008, +0.0121], ahead of `space_control` (+0.0032) and `byline` (+0.0025) | + `team_motion` +0.0075 |
| 3 | stop: `space_control` −0.0018 [−0.0075, +0.0039] | stop: `byline` +0.0057 [−0.0004, +0.0125] |
| selected | 3 groups, 13 features, macro 0.1462 | 3 groups, 14 features, macro 0.1474 |

The full 19-group state scores 0.1400 (E4's 24-group A: 0.1463). The figures are
`results/figures/e4c_selection.png` and `e4c_targets.png`.

## E4d: held-out test matches (36 matches, 3,712 situations)

### Table A, end to end

The macro score is the mean Brier skill over the three targets. Each target shows its Brier
skill, then its log-loss gain in brackets; both are relative to the base rate, and higher is
better.

| Representation | Groups | Macro Brier skill | Next action | Possession end | Final-third entry |
|---|---|---|---|---|---|
| base rate | — | 0 | 0 (0) | 0 (0) | 0 (0) |
| original ball method | — | 0.0959 | 0.064 (+0.011) | −0.012 (−0.068) | 0.236 (+0.136) |
| play2vec | — | 0.0636 | 0.023 (−0.013) | −0.027 (−0.093) | 0.195 (+0.108) |
| ball-only, corrected A | 1 | 0.1059 | 0.057 (+0.005) | 0.008 (−0.042) | 0.253 (+0.154) |
| original multi-agent, trajectory | 4 | 0.0953 | 0.067 (+0.009) | −0.006 (−0.063) | 0.224 (+0.128) |
| all 19 groups, corrected A | 19 | 0.1296 | 0.116 (+0.054) | 0.017 (−0.051) | 0.256 (+0.151) |
| **selected, corrected A** | 3 | **0.1324** | 0.106 (+0.041) | 0.018 (−0.056) | 0.274 (+0.165) |
| E4's selected B | 3 | 0.1415 | 0.118 (+0.066) | 0.028 (−0.019) | 0.278 (+0.163) |
| E4's selected C | 3 | 0.1094 | 0.072 (+0.009) | 0.001 (−0.045) | 0.254 (+0.147) |

How the corrected selection compares with each row. Each cell is a difference: the macro Brier
skill, or for a target, Brier gain / log-loss gain. Brackets hold the match-level 95% interval;
a gain is bold when its interval is entirely above zero and italic when it is entirely below.

| Selected corrected A minus … | Macro | Next action | Possession end | Final-third entry |
|---|---|---|---|---|
| original ball method | **+0.037** [+0.026, +0.047] | **+0.017** / **+0.030** | **+0.016** / +0.012 | **+0.019** / **+0.029** |
| ball-only, corrected A | **+0.027** [+0.020, +0.033] | **+0.020** / **+0.037** | +0.005 / −0.015 | **+0.010** / **+0.011** |
| play2vec | **+0.069** [+0.057, +0.080] | **+0.034** / **+0.054** | **+0.023** / **+0.037** | **+0.040** / **+0.056** |
| original multi-agent | **+0.037** [+0.027, +0.046] | **+0.016** / **+0.033** | **+0.012** / +0.007 | **+0.025** / **+0.036** |
| all 19 groups, corrected A | +0.003 [−0.010, +0.015] | −0.004 / −0.012 | +0.000 / −0.005 | **+0.009** / **+0.014** |
| E4's selected B | *−0.009* [−0.016, −0.002] | −0.005 / *−0.025* | −0.006 / *−0.038* | −0.002 / +0.002 |
| E4's selected C | **+0.023** [+0.013, +0.034] | **+0.014** / **+0.032** | **+0.009** / −0.011 | **+0.010** / **+0.018** |

The log-loss of possession end is worse than the base rate for every representation, as in E4.

### Table B, one composition under every temporal representation

Macro Brier skill under each representation. *Final frame* computes the features from the final
frame alone; *last frame* computes them from the whole situation but compares only the final
frame (as B does); *trajectory* compares all frames with DTW (as C does).

| Composition | Final frame | Last frame | Trajectory | Final frame minus trajectory |
|---|---|---|---|---|
| ball-only | 0.1059 | 0.1059 | 0.0980 | +0.008 [−0.001, +0.016] |
| original multi-agent | 0.1278 | 0.1279 | 0.0953 | **+0.033** [+0.024, +0.041] |
| all 19 groups | 0.1296 | 0.1295 | 0.1012 | **+0.029** [+0.020, +0.036] |
| selected, corrected A | 0.1324 | 0.1324 | 0.1075 | **+0.025** [+0.017, +0.033] |
| E4's selected B/C | not allowed (motion) | 0.1415 | 0.1094 | last frame: **+0.032** [+0.024, +0.040] |

- **The goalkeeper rule changes almost nothing.** Final frame minus last frame is at most 0.0001
  for every composition, and exactly 0 for ball-only and the corrected selection, which read no
  goalkeeper.
- **The state beats the trajectory for every composition with player information.** For the
  corrected selection the Brier gains are +0.009, +0.008 and +0.018 on the three targets, each
  with an interval above zero.

### Table C, motion and history added to the corrected state

Each row is the corrected selection plus the groups named, compared at the final frame. It is
measured against the corrected selection under the same computation (+0.1324).

| Added | Macro | Next action | Possession end | Final-third entry |
|---|---|---|---|---|
| `ball_motion` | **+0.009** [+0.002, +0.017] | **+0.006** / **+0.018** | +0.007 / +0.025 | +0.000 / −0.001 |
| `team_motion` | **+0.011** [+0.005, +0.017] | +0.004 / **+0.016** | **+0.008** / **+0.032** | +0.005 / +0.004 |
| `player_speed` | +0.003 [−0.003, +0.010] | −0.000 / +0.004 | +0.004 / **+0.022** | +0.001 / +0.001 |
| `carrier_motion` | **+0.010** [+0.002, +0.017] | +0.005 / **+0.012** | **+0.007** / **+0.026** | +0.003 / +0.002 |
| `closing_speed` | −0.002 [−0.006, +0.002] | −0.001 / −0.004 | +0.000 / −0.001 | −0.002 / −0.004 |
| all five motion groups | +0.008 [−0.000, +0.018] | +0.004 / +0.015 | **+0.008** / +0.028 | −0.000 / −0.004 |
| all five historical summaries | −0.003 [−0.011, +0.005] | +0.001 / −0.002 | −0.001 / +0.016 | −0.005 / −0.008 |
| motion and history (10) | −0.001 [−0.010, +0.009] | +0.005 / +0.009 | +0.001 / +0.024 | −0.007 / *−0.014* |

- **The gains from motion are in next action and possession end.** On final-third entry no
  motion group helps.
- **One motion group helps more than all five.** `team_motion` alone gains +0.011, all five
  together only +0.008. This is the equal-weight dilution E4 saw: every group added shrinks the
  others' share of the distance.
- **Only the five single-group additions were planned this way.** They were chosen alike, but
  E4's selection was known when the plan was written (see Deviations).

## Interpretation

- **The temporal finding survives the correction.** For every composition with player
  information, comparing one moment beats comparing the 5 s trajectory with DTW by 0.025 to
  0.033 macro Brier skill. That includes a state that sees nothing before its frame. It is not
  an artefact of the motion groups or of the goalkeeper rule.
- **A strict state is a little weaker than a state with motion.** The gap is about 0.009 to
  0.011 macro Brier skill, and it lies mostly in the log-loss of next action and possession end.
- **The best representation is a current state, not a trajectory.** It is the final frame's
  spatial context (the ball, the players around it) plus the teams' current velocity.
- **History beyond the 0.2 s of motion adds nothing** in either branch.
- **Which state groups matter is stable.** With and without motion, `around_ball_context` is the
  strongest addition to ball position. Team shape, space control and relative lines help when
  added alone, but none of them is needed once `around_ball_context` is in.
- **`pitch_context` is a weak second choice.** The corrected selection took it second (+0.0063,
  with a lower bound of +0.0008), and it describes the ball's position relative to the goal and
  touchline, which `ball_position` largely encodes already. Its own contribution on the test
  matches was not planned as a comparison, so it is not measured there.

## Deviations and limitations

- **Not blind to E4's results.** Unlike E4, this correction was designed after E4's results
  were known (disclosed in the protocol). Its development stages are mechanical, from
  `ball_position` alone, so that knowledge cannot steer the selection. The E4d plan adds every
  motion group alike rather than `team_motion` alone, but the plan was still written knowing that
  E4 had selected `team_motion`.
- **The test matches are not untouched.** As in E4, they were already used by E1 to E3, and by
  E4's own E4d. Nothing in the correction was tuned on them.
- **The audit is a reading of the code.** It is backed by tests on synthetic tracking and by the
  measured audit on the development matches. A dependency hidden in the prepared corpus itself
  would not show up. Such dependencies are fixed metadata: the attacking direction is inferred
  per period from the whole match.
- **No deviations from `PROTOCOL.md`.**
