# E4 without the A correction: tactical feature exploration and ablation

**RQ4: Which tactical feature groups contribute to predictive validity, and how does their
contribution depend on the temporal representation?**

The method is pre-registered in [`PROTOCOL.md`](PROTOCOL.md), committed in `1e020a3` before
any E4 configuration was scored (D59). This README gives the results, how to reproduce them,
and every departure from the protocol.

> **Correction (D60).** Configuration A here is not a strict single-frame state: it admits the
> five current-motion groups and computes its features from the whole 5 s situation.
> [`../e4-a-correction/`](../e4-a-correction/README.md) re-runs A with the instantaneous groups
> only, computed from the final frame alone, and leaves every result below as it was.
> [`../README.md`](../README.md) explains what went wrong and gives E4's results with the
> correction. This is the run as it was first done, before the correction.

## In short

1. **Three groups are enough.**
   - From `ball_position` alone, forward selection picks the same two groups in all three
     temporal configurations, in the same order: `around_ball_context` (the counts and
     distances of players near the ball), then `team_motion` (each team's centroid velocity).
   - It then stops. The next candidate's gain is not distinguishable from zero across matches.
   - On the 36 held-out test matches, these 3 groups (14 features) match the full eligible
     representation (24 to 29 groups, 61 to 76 features). Every confidence interval of the
     difference in macro Brier skill includes zero.
2. **The current state beats the trajectory, and not because of the features.**
   - On the test matches, comparing only the last frame beats comparing the 5 s trajectory with
     DTW, for every composition with team information.
   - For the selected 3 groups the last frame gains +0.032 macro Brier skill (95% match-level
     interval +0.024 to +0.040), and it is better on all three targets and both metrics.
   - Feature selection run separately on each representation does not close this gap.
3. **Historical summaries add nothing.**
   - The history-augmented branch selected no historical group.
   - On the test matches, adding all five historical groups to the selected state makes every
     target worse (macro −0.017, interval −0.025 to −0.009).
4. **Team information helps only as a state.**
   - At the last frame, the selected 3 groups beat ball-only by +0.036 macro Brier skill, and
     the original multi-agent composition by +0.046.
   - Along a trajectory, the original multi-agent composition is no better than ball-only (as in
     E1). The selected groups beat ball-only there by only +0.011.

These are statements about forecasting outcomes (predictive validity), not about tactical
similarity as a coach would judge it.

## Setup

The protocol has the full details. In summary:

- **Data:**
  - **Development:** E4a to E4c used the 37 development matches, 3,703 situations: PFF 32 matches
    and 3,114 situations, IDSSE 4 and 453, Metrica 1 and 136.
  - **Test:** E4d used the 36 test matches, 3,712 situations: PFF 32 and 3,234, IDSSE 3 and 339,
    Metrica 1 and 139.
  - **Evaluation:** leave one match out within each set.
  - **Same population:** every configuration was scored on the same situations
    (`same_population: true` in each `run*.json`).
- **Temporal configurations:**

  | | Comparison frames | DTW | Eligible groups |
  |---|---|---|---|
  | A: current state | last frame | none | 24 (T1 + T2) |
  | B: history-augmented state | last frame | none | 29 (+ T3) |
  | C: full trajectory | 125 | 10-frame band (E1's) | 29 |

  Features are always computed from the whole 5 s window first.
- **Distance:** weighted RMS, with each group weighted 1 and each feature at its physical scale.
  There is no tuning.
- **Retrieval and scoring:** k = 20, prior strength 1, scored by Brier score and log-loss.
- **Selection score:** the macro Brier skill, the mean over the three targets of
  1 − Brier / base-rate Brier.
- **Forward selection:** starts from `ball_position`. It keeps a group only if it raises the
  selection score by at least 0.001 with a match-level 95% interval above zero.

## Reproduce

From the repository root, at this folder's final commit:

```bash
# 1. The 73-match corpus (as in E1; skip if already prepared)
uv run stratalign prepare --datasets metrica idsse pff --out outputs/experiments/corpus

# 2. E4a-E4c on the development matches (last frame ~50 min; trajectory ~5 h, resumable)
uv run stratalign feature-ablation develop --configurations current_state history_state \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4 --workers 14
uv run stratalign feature-ablation develop --configurations trajectory \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4 --workers 14

# 3. Freeze, then E4d on the test matches (~20 min)
uv run stratalign feature-ablation freeze --results-dir outputs/experiments/e4
uv run stratalign feature-ablation benchmark \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4 --workers 14

# 4. Figures
uv run stratalign feature-ablation figures --results-dir outputs/experiments/e4
```

- **Resuming:** each configuration's per-situation scores are cached in `--cache-dir` (default
  `outputs/experiments/e4_cache`), so a stopped run carries on where it was. `--workers` changes
  only the speed.
- **Where the results go:** drop `--results-dir` to write into this folder, which overwrites the
  committed results.

## Files

| Path | What it holds |
|---|---|
| `PROTOCOL.md` | the pre-registered method |
| `results/configs/<key>.json` | every one of the 350 distance configs, in `stratalign spec` form (`last_frame_*` for A and B, which share them; `trajectory_*` for C) |
| `results/development/<configuration>/trials.csv` | E4a and E4b, one row per trial and target: status, the scores and gains, the contribution and its match-level interval |
| `results/development/<configuration>/references.csv` | ball-only, original multi-agent and full |
| `results/development/<configuration>/selection.json` | every iteration: the candidates and their scores, the winner, its gain and interval, the stopping reason |
| `results/development/<configuration>/candidates.csv` | every candidate of every iteration, on every target |
| `results/development/run_*.json` | each development run's commit, versions, population and timing |
| `results/frozen.json` | the selections and E4d's 23 entries, committed before E4d (`3b4577b`) |
| `results/test/benchmark.csv`, `comparisons.csv`, `run.json` | E4d: every row's scores, and the planned comparisons with match-level intervals |
| `results/figures/` | every figure, as `.png` and `.pdf` |
| `logs/` | the console output of every run |

## E4a: tactical categories (development)

The values are the change in macro Brier skill, with the 95% match-level interval in brackets.
Additive is Gain(ball + C) − Gain(ball); removal is Gain(full) − Gain(full − C). Bold marks an
interval that excludes zero. The per-target Brier and log-loss values are in `trials.csv` and
the `e4a_*` figures.

| Category | A additive | B additive | C additive | A removal | B removal | C removal |
|---|---|---|---|---|---|---|
| ball positioning | +0.0012 | +0.0012 | +0.0027 | +0.0038 | **+0.0054** [+0.0012, +0.0097] | +0.0041 |
| ball dynamics | +0.0058 | +0.0058 | **+0.0081** [+0.0022, +0.0136] | +0.0007 | **+0.0032** [+0.0006, +0.0057] | +0.0011 |
| historical context | ineligible | +0.0074 | −0.0019 | ineligible | +0.0012 | +0.0001 |
| team shape | **+0.0123** [+0.0019, +0.0224] | **+0.0123** | −0.0023 | −0.0006 | +0.0012 | −0.0005 |
| team dynamics | **+0.0092** [+0.0006, +0.0180] | **+0.0092** | +0.0058 | +0.0021 | **+0.0032** [+0.0008, +0.0056] | +0.0002 |
| tactical positioning | +0.0051 | +0.0051 | +0.0001 | +0.0002 | +0.0022 | +0.0003 |
| local interactions | **−0.0185** [−0.0312, −0.0061] | **−0.0185** | **−0.0169** [−0.0269, −0.0073] | **−0.0101** [−0.0185, −0.0016] | −0.0060 | +0.0029 |
| space and opportunities | +0.0133 | +0.0133 | +0.0017 | +0.0005 | +0.0019 | +0.0011 |

- **A and B add the same way.** Their additive configurations are identical, because both
  compare the last frame.
- **Standalone macro skill**, in the order A, B, C (reference: ball-only scores 0.1237 at the last
  frame and 0.1062 along the trajectory):

  | Category | A | B | C |
  |---|---|---|---|
  | ball positioning | 0.1249 | 0.1249 | 0.1089 |
  | tactical positioning | 0.1116 | 0.1116 | 0.1023 |
  | historical context | ineligible | 0.1128 | 0.0988 |
  | space | 0.1081 | 0.1081 | 0.0902 |
  | team shape | 0.0931 | 0.0931 | 0.0747 |
  | local interactions | 0.0365 | 0.0365 | 0.0331 |
  | team dynamics | 0.0023 | 0.0023 | unsupported |
  | ball dynamics | −0.0213 | −0.0213 | unsupported |

**What it shows:**

- **No category beats ball positioning alone.** Without the ball, nothing forecasts as well.
- **Team information improves on ball-only similarity only as a state.** Team shape and team
  dynamics help significantly at the last frame and not at all along a trajectory.
- **Local interactions, taken as a whole, hurt badly** in every representation.
  - The category has 8 groups. With equal group weights, adding all 8 leaves the ball 1/9 of
    the distance.
  - Three of its groups, all carrier-dependent, significantly hurt when added to the ball
    at the last frame (E4b).
  - It contains the best single group as well (`around_ball_context`).
- **Removing a whole category from the full representation rarely matters.** The groups are
  redundant with each other.

## E4b: feature groups (development)

The heatmaps (`figures/e4b_{additive,removal,standalone}_{brier,log_loss}.png`) show every group
for every target and representation, and `trials.csv` holds the numbers.

**Additive contributions with match-level intervals above zero**, in macro Brier skill:

| A and B (last frame) | C (trajectory) |
|---|---|
| `around_ball_context` +0.0162 | `around_ball_context` +0.0104 |
| `team_compactness` +0.0139 | `ball_motion` +0.0081 |
| `space_control` +0.0133 | |
| `team_extent` +0.0125 | |
| `team_centroids` +0.0120 | |
| `team_motion` +0.0097 | |
| `relative_lines` +0.0073 | |

**Additive contributions with intervals below zero:**

- **At the last frame:** `offensive_support` −0.0079, `closing_speed` −0.0071 and
  `defensive_pressure` −0.0052. These are the carrier-dependent groups. In B, `ball_peak_speed`
  is −0.0179 as well.
- **Along the trajectory:** `ball_peak_speed` −0.0196, `ball_start` −0.0183, `nearest_defenders`
  −0.0183 and `carrier_status` −0.0159.

**How the contributions change with the representation:**

- **Team shape and space switch off along a trajectory.**
  - `team_compactness`, `team_extent`, `team_centroids` and `space_control` are among the most
    useful additions at the last frame.
  - They add nothing along a trajectory.
- **Ball motion switches on along a trajectory.** It helps significantly only there: as a
  sequence of velocities it carries the path the ball took.
- **The historical summaries never help as additions.**
  - `ball_progress`, `ball_motion_over_1s` and `team_motion_over_1s` are positive on some
    targets, but none has an interval above zero.
  - `ball_peak_speed` hurts in both representations that can use it.
- **The carrier-dependent groups are undefined in 52% of last frames** (no carrier within 2 m).
  - Added to the ball they hurt, because in half the comparisons the ball's weight jumps from
    1/2 to 1 when one side has no carrier.
- **Unsupported standalone trials (N/A):**
  - **Both last-frame representations:** `carrier_status` (the flag alone is not a distance),
    `closing_speed`, `defensive_pressure` and `offensive_support` (undefined for 1,922 of
    3,703 situations), and `space_control` (8 situations with the ball beyond the last control
    cell).
  - **Trajectory:** every velocity-based group, and those two categories, because their first
    frames (before the velocity lag) are undefined for every situation.
  - All of them remain in the additive and removal trials.
- **Removals rarely matter**, except in the current state (A). There, removing any of
  `nearest_defender_position` (−0.0065), `nearest_defenders` (−0.0045), `around_ball_context`
  (−0.0034) or `relative_lines` (−0.0015) significantly *improves* the full representation.
  - For `around_ball_context`, the best single addition to the ball, this shows how much a
    group's contribution depends on what else is in the distance.
  - With 23 other groups, the information it carries is already largely present, and its weight
    dilutes the rest.

These are marginal contributions in one composition each, not causal effects or global importances.

## E4c: forward selection (development)

| Iteration | A: current state | B: history-augmented | C: trajectory |
|---|---|---|---|
| start | `ball_position` 0.1237 | `ball_position` 0.1237 | `ball_position` 0.1062 |
| 1 | + `around_ball_context` **+0.0162** [+0.0039, +0.0280] | same | + `around_ball_context` **+0.0104** [+0.0036, +0.0173] |
| 2 | + `team_motion` **+0.0075** [+0.0004, +0.0143] | same | + `team_motion` **+0.0089** [+0.0031, +0.0152] |
| 3 (stop) | `byline` +0.0057 [−0.0004, +0.0125] | same | `space_control` +0.0017 [−0.0037, +0.0066] |
| selected | 3 groups, 14 features, **0.1474** | same, **0.1474** | same 3 groups, **0.1255** |
| full eligible | 0.1463 | 0.1475 | 0.1220 |

The scores are in macro Brier skill. The stopping candidate in iteration 3 is shown with its gain,
which was rejected because its interval includes zero.

- **The three branches agree.** They select the same groups in the same order. The
  history-augmented branch never chose a historical summary: its runners-up in iteration 2
  included `team_motion_over_1s`, which `team_motion` beat.
- **Greedy selection is a heuristic.** The selected composition is not claimed to be optimal.
- **Figures:** `figures/e4c_selection.png` and `figures/e4c_targets.png`.

## E4d: held-out test matches (36 matches, 3,712 situations)

Benchmark A (end to end), as gains over the base rate. A positive gain is better. The base-rate
Brier scores are 0.405 (next action), 0.522 (possession end) and 0.500 (final third).

| Representation | Temporal | Groups / features | NA Brier | NA log-loss | PE Brier | PE log-loss | FT Brier | FT log-loss | Macro skill | Mean Brier gain |
|---|---|---|---|---|---|---|---|---|---|---|
| original ball-only (`ball`) | native: DTW, Euclidean m | 1 / 2 | +0.0260 | +0.0110 | −0.0064 | −0.0675 | +0.1179 | +0.1358 | 0.0959 | 0.0458 |
| play2vec | native | — | +0.0092 | −0.0129 | −0.0139 | −0.0927 | +0.0974 | +0.1084 | 0.0636 | 0.0309 |
| original multi-agent | C (E1's setting) | 4 / 12 | +0.0273 | +0.0088 | −0.0029 | −0.0627 | +0.1122 | +0.1282 | 0.0953 | 0.0455 |
| full, current state | A | 24 / 61 | +0.0470 | +0.0541 | +0.0161 | −0.0439 | +0.1427 | +0.1688 | 0.1440 | 0.0686 |
| full, history-augmented | B | 29 / 76 | +0.0469 | +0.0530 | **+0.0167** | −0.0385 | **+0.1451** | **+0.1723** | **0.1459** | **0.0696** |
| full, trajectory | C | 29 / 76 | +0.0332 | +0.0062 | −0.0011 | −0.0535 | +0.1218 | +0.1419 | 0.1078 | 0.0513 |
| **selected**, current state | A | 3 / 14 | **+0.0478** | **+0.0664** | +0.0148 | **−0.0185** | +0.1392 | +0.1630 | 0.1415 | 0.0673 |
| **selected**, history-augmented | B | 3 / 14 | (same config as the row above) | | | | | | | |
| **selected**, trajectory | C | 3 / 14 | +0.0293 | +0.0091 | +0.0007 | −0.0452 | +0.1273 | +0.1469 | 0.1094 | 0.0525 |

NA is next action, PE possession end and FT final third.

**Primary comparisons** (differences in gain, with 95% match-level intervals):

| Comparison | Macro skill | Brier on NA / PE / FT |
|---|---|---|
| selected (A/B) − ball-only, last frame | **+0.0356** [+0.0263, +0.0445] | **+0.025** / **+0.011** / **+0.013** |
| selected (C) − ball-only, trajectory | **+0.0114** [+0.0028, +0.0198] | +0.003 / **+0.006** / **+0.008** |
| selected (A) − full (A) | −0.0025 [−0.0110, +0.0059] | none significant |
| selected (B) − full (B) | −0.0044 [−0.0123, +0.0033] | none significant (FT log-loss −0.009, significant) |
| selected (C) − full (C) | +0.0016 [−0.0073, +0.0101] | none significant |
| selected (A/B) − original multi-agent | **+0.0462** [+0.0359, +0.0559] | **+0.021** / **+0.018** / **+0.027** |
| selected (C) − original multi-agent | **+0.0141** [+0.0036, +0.0236] | +0.002 / +0.004 / **+0.015** |

**Benchmark B: the same composition, last frame against trajectory** (last frame − trajectory):

| Composition | Macro skill | Brier on NA / PE / FT |
|---|---|---|
| ball-only | +0.0079 [−0.0007, +0.0163] | −0.004 / **+0.010** / **+0.008** |
| original multi-agent | **+0.0326** [+0.0237, +0.0413] | **+0.014** / **+0.012** / **+0.021** |
| selected (all three branches) | **+0.0321** [+0.0243, +0.0400] | **+0.019** / **+0.014** / **+0.012** (log-loss significant on all three too) |

**Benchmark C: historical summaries:**

- **Adding all five historical groups to the selected state** makes every target worse on both
  metrics: macro **−0.0170** [−0.0250, −0.0094].
- **The history-augmented selection** contains no historical group, so removing them changes
  nothing (identical configs).

All of E4d's rows and intervals are in `results/test/`.

## Interpretation

- **The current tactical state is sufficient.** A last-frame state built from the ball, the
  players around it and the teams' current motion carries the outcome-relevant information. It
  matches the representation with all 29 groups on held-out matches.
- **Explicit trajectories cost predictive validity.** The loss persists after the features are
  selected separately for the trajectory, so the state-versus-path finding (E2, D47) is not an
  artefact of a feature set tuned for states. Along a path, team features that help as a state
  (shape, space) stop helping, and only motion-like information (`ball_motion`) gains.
- **Historical summaries do not add information beyond the current state**, and adding them
  hurts.
- **Target-specific trade-offs remain.**
  - Possession end stays the hardest target. Its log-loss gain is negative for every
    representation: forecasts from 20 precedents are over-confident relative to the base rate.
  - The selected state has the best log-loss on it among the retrieval methods (−0.0185). The
    full history-augmented representation has the best Brier score (+0.0167, against +0.0148).
  - On final-third entry the full history-augmented representation is slightly ahead
    (+0.1451 Brier gain, against +0.1392 for the selected state; the log-loss difference is
    significant).

## Deviations and limitations

- **The trajectory run was resumed twice.**
  - It was stopped twice by a 2-hour limit on background jobs and resumed from the per-config
    cache.
  - A config's scores do not depend on the run that computed them, so this changes nothing.
  - `run_trajectory.json` describes only the last segment, and records `dirty: true`: an
    uncommitted change to the figures module (drawing only) was in the tree.
  - The scoring code is identical from `1e020a3` to `3b4577b`: only docs and
    `visualization/ablation.py` changed (`git diff --stat 1e020a3 3b4577b -- src`).
- **Figure fixes after the protocol.** Cells not yet run are now marked rather than called
  ineligible, and branch B is drawn dashed so that it shows where it follows A. Neither changes a
  number.
- **Keeper and player choice use the whole window.** The goalkeepers and the observed players are
  chosen over the whole 5 s window (recorded in the protocol before running). That leaves the
  last-frame configurations unaffected, and the trajectory configurations reading only within the
  query.
- **The test matches are not untouched by earlier experiments.**
  - E1 to E3 were evaluated on all 73 matches, so the test matches had been seen.
  - E4's temporal configurations come from the specification and were not tuned in E4. Its
    selection used only development matches, and E4d ran once from a committed `frozen.json`.
  - But the authors knew from E2 that last-frame comparison did well, test matches included.
- **Equal group weights.** The ball's share of the distance falls as groups are added. This is
  part of why large additions (local interactions, all historical groups) hurt; other weightings
  were out of scope.
- **The sample.** 37 development matches, 32 of them PFF. The intervals are not corrected for
  the many comparisons, and greedy selection with this stopping rule is conservative: it found
  three groups. A larger corpus might support more.
- **Many configurations are identical.** All three selections are the same composition, so
  several E4d rows are the same configuration and are marked as such.
