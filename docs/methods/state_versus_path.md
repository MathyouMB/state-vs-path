# State versus path: the full similarity grid

Does a precedent's predictive value come from **where everyone is now** (the state) or from
**how they got there** (the path)? This preliminary experiment crosses the three trajectory
distances with four temporal settings, on the development matches only (D47).

Code: `src/core/application/evaluation/state_versus_path.py`, `stratalign state-versus-path`.
Record: `outputs/evaluations/2026-12-11_23-08-19_state-versus-path` (`grid.csv`, `tables.md`,
`sanity.json`, `evaluation.json`; base 2dacca6 with this work uncommitted, the diff saved beside
it as `worktree.patch`).

```bash
uv run stratalign state-versus-path --name state-versus-path --workers 14   # 7.5 min, M4 Max
```

## The grid

| setting | frames compared (0-based, 125-frame situation) | how frames are compared |
|---|---|---|
| Full 5s with DTW | 0-124 (125) | banded DTW, Sakoe-Chiba band of 10 frames (0.4 s): the distances' own setting |
| Full 5s without DTW | 0-124 (125) | frame t against frame t (the same kernel with a band of 0) |
| Last 1s | 100-124 (25) | frame t against frame t |
| Last frame only | 124 (1) | the one frame |
| *Last 0.2s (sanity check only)* | 120-124 (5) | frame t against frame t |

Within a similarity measure nothing else changes: the same features, normalisation scales, group
weights, interaction scales and mirror invariance (D29). The features are always computed from
the whole 5 s window and then cut to the frames compared, so a velocity at frame 124 (the
interaction distance's closing speed, 0.2 s lag) reads frames 119-124, all inside the window.
`sanity.json` checks, on 500 situations, that each cell reads exactly those rows.

- **Ball-only** (`ball`): ball x, y; frame cost the Euclidean distance in metres.
- **Multi-agent** (`multi_agent`): 13 features, ball and team shape (centroids, compactness,
  width, depth, deepest defender), each divided by a pitch scale; frame cost the mean over 5 groups
  of each group's RMS difference. Positions only: it has no velocities.
- **Interaction-aware** (`interaction`): the 13 plus pressure on the carrier, two support
  distances and the nearest opponent's closing speed; frame cost the mean over 8 groups. In a frame
  without a confident carrier the 3 interaction groups add neither cost nor weight.

**Aggregation across frames.** The distance is the summed frame cost along the alignment path
divided by the number of frames compared. Without DTW the path is the diagonal, so the distance
is the mean frame cost over the frames compared, and a constant difference gives the same
distance whatever the number of frames (tested). With DTW the path may be longer than the
number of frames, but the cost is still divided by that number. The distance is the smaller of
the distance to the query and to its left-right mirror image, mirrored as a whole sequence.

## Protocol and definitions

- **Situations.** The first 5 s (125 frames at 25 Hz) of each possession, cut at the 5 s mark,
  which is the query point. Possessions shorter than 5 s are left out (10,762 in the development
  matches), as are situations whose possession ended inside the window (32), whose ball is missing
  (958), and whose player tracking is too incomplete for the multi-agent distances. Every method
  sees exactly the same 4,507 situations.
- **Partition (D39).** Development: 42 matches, 4,507 situations (Metrica 1 / 136, IDSSE 4 / 453,
  PFF 32 / 3,114, SoccerTrack 5 / 804). Test: 41 matches, 4,581 situations, reserved: they are not
  loaded into the run, and only counted here. There is no separate validation set: nothing was
  tuned in this experiment.
- **Leave one match out within the development matches.** Each situation is a query; its
  candidates are every situation of the *other* 41 development matches, the same pool for every
  method.
- **k = 20**, fixed. The 60 nearest are ranked so that neighbours with an undefined label can be
  skipped; the forecast uses the 20 nearest with a label.
- **Labels (D6)**, with base rates over the development situations:

  | target | classes and base rates | horizon after the 5 s mark |
  |---|---|---|
  | Next action | the possessing team's first event after the window: pass 76.1%, loss 19.7% (ball lost, ball out, unmarked turnover), shot 2.8%, stoppage 1.4% (foul won) | to that event: median 1.7 s (quartiles 0.8-3.0 s, 90th percentile 4.7 s) |
  | Possession end | how the possession ends: turnover 66.4%, out of play 18.6%, shot 9.8%, foul won 5.2% (21 situations undefined, skipped for this target) | to the possession's end: median 8.7 s (quartiles 3.4-18.6 s, 90th percentile 32.0 s) |
  | Final third | does the ball enter the attacking third (x > 17.5 m) at any observed frame after the window, before the possession ends: yes 52.0% | the same as possession end |

  There is no fixed horizon: each label runs to its event or to the end of the possession.
- **Base rate.** For a query from match m: the class frequencies of the development situations of
  the other matches, add-one smoothed, p_c = (n_c + 1) / (N + C). The query's own label is never
  used.
- **Retrieval forecast.** The 20 neighbours' outcome frequencies shrunk toward that base rate by
  one pseudo-observation: p_c = (k_c + base_c) / (20 + 1).
- **Brier score**, multi-class: the sum over classes of (p_c - 1[y = c])^2, between 0 and 2, averaged
  over the queries. The two-class final third is scored the same way, so its score is twice the
  usual binary (p - y)^2.
- **Brier gain** = base-rate Brier score - retrieval Brier score (positive is better). The mean
  gain is the plain mean of the three targets' gains.

## Results (k = 20, 42 development matches, 4,507 situations)

The base-rate rows are 0 by definition. Best cell in bold.

**1. Mean Brier gain across the three targets**

| Similarity measure | Full 5s with DTW | Full 5s without DTW | Last 1s | Last frame only |
|---|---|---|---|---|
| Ball-only | +0.05495 | +0.05415 | +0.05461 | +0.05932 |
| Multi-agent | +0.05247 | +0.05228 | +0.05830 | +0.06320 |
| Interaction-aware | +0.04950 | +0.04844 | +0.05870 | **+0.06362** |
| Global base rate | 0 | 0 | 0 | 0 |

**2. Next-action Brier gain**

| Similarity measure | Full 5s with DTW | Full 5s without DTW | Last 1s | Last frame only |
|---|---|---|---|---|
| Ball-only | +0.01946 | +0.01903 | +0.01793 | +0.02131 |
| Multi-agent | +0.02251 | +0.02272 | +0.02733 | **+0.03326** |
| Interaction-aware | +0.01863 | +0.01723 | +0.02669 | +0.03255 |
| Global base rate | 0 | 0 | 0 | 0 |

**3. Possession-end Brier gain**

| Similarity measure | Full 5s with DTW | Full 5s without DTW | Last 1s | Last frame only |
|---|---|---|---|---|
| Ball-only | +0.00279 | +0.00327 | +0.00279 | +0.00364 |
| Multi-agent | +0.00167 | +0.00150 | +0.00624 | +0.00800 |
| Interaction-aware | -0.00106 | -0.00093 | +0.00543 | **+0.01008** |
| Global base rate | 0 | 0 | 0 | 0 |

**4. Final-third Brier gain**

| Similarity measure | Full 5s with DTW | Full 5s without DTW | Last 1s | Last frame only |
|---|---|---|---|---|
| Ball-only | +0.14259 | +0.14015 | +0.14311 | **+0.15300** |
| Multi-agent | +0.13323 | +0.13262 | +0.14131 | +0.14833 |
| Interaction-aware | +0.13094 | +0.12902 | +0.14396 | +0.14822 |
| Global base rate | 0 | 0 | 0 | 0 |

**Raw global base-rate Brier scores:** next action 0.38283, possession end 0.51256, final third
0.49988 (4,507, 4,486 and 4,507 forecasts). Every cell's raw Brier score is in `tables.md` and
`grid.csv`.

**Reference: `end_state` (37 engineered features, mean of the last 0.2 s), same protocol.** Brier
gain: next action +0.03889, possession end +0.01375, final third +0.15636, **mean +0.06967**
(Brier scores 0.34394, 0.49881, 0.34352). Two caveats make it optimistic against the grid: its
features were designed on 26 of these 42 development matches (`end_state_development.md`), and its
feature scales are standard deviations over the tracking of all 83 matches, test matches included
(no labels, D36). Refitting the scales per fold changed its mean gain by 0.0003 on all 83 matches
(PR #244, not merged).

**Not run:** none. All 12 cells, `end_state` and the three last-0.2 s runs completed.

**Last 0.2 s** (sanity check, not in the grid): mean gain ball +0.05788, multi-agent +0.06252,
interaction +0.06217.

## Sanity check: the last 1 s and the last 0.2 s

Earlier exploration (`end_state_development.md`, section 4) reported +0.0598 for both the last 1 s
and the last 0.2 s. Its scripts were not kept, so they were rebuilt from that section's
description: the 13 multi-agent features divided by the pitch scales and each group by the square
root of its size, compared frame by frame, mirror-invariant, on the 26 development matches of the
time (2,975 situations, the same count as then). The rebuild reproduces the recorded numbers:

| frames | recorded | rebuilt, mean of per-frame distances | rebuilt, Euclidean over all frames |
|---|---|---|---|
| every 5th frame | +0.0487 | +0.04809 | +0.04866 |
| last 25 frames (1 s) | +0.0598 | +0.05973 | +0.06000 |
| last 5 frames (0.2 s) | +0.0598 | +0.05979 | +0.05980 |
| last frame | +0.0606 | +0.06063 | +0.06063 |

**Verdict: a near-plateau hidden by rounding, not an implementation error.** The two settings read
different frames (100-124 against 120-124), compute different distances for every pair, and share
the same 20 neighbours for 0.1% of the queries (74% of neighbours in common on average); their
gains differ by 0.00006, below the four decimals reported. On the 42 development matches the two
separate: +0.05991 against +0.06286 in the rebuild. The recorded "last 2 s" (+0.0548) and "last
1 s" (+0.0598) do not match any rebuilt variant to four decimals (the 1 s rows give +0.0597 and
+0.0600; subsampling every 5th frame gives +0.0581 to +0.0594), so the lost scripts differed in
some small detail, which cannot be recovered. Scripts and logs: `sanity_scripts/` in the record.

The grid's own check (`sanity.json`, 4,507 queries, 2,000 random cross-match pairs for the
distances):

| first | second | mean gains | identical top-20 sets | mean top-20 overlap | pairs with identical distance | distance rank correlation | identical forecasts, worst target |
|---|---|---|---|---|---|---|---|
| ball last 1s | ball last 0.2s | +0.05461 / +0.05788 | 0.0% | 36.2% | 0.0% | 0.983 | 3.3% |
| multi-agent last 1s | multi-agent last 0.2s | +0.05830 / +0.06252 | 0.1% | 71.6% | 0.0% | 0.992 | 10.8% |
| interaction last 1s | interaction last 0.2s | +0.05870 / +0.06217 | 0.0% | 57.5% | 0.0% | 0.913 | 6.7% |
| ball last 0.2s | ball last frame | +0.05788 / +0.05932 | 0.8% | 76.1% | 0.1% | 0.999 | 16.6% |
| multi-agent last 0.2s | multi-agent last frame | +0.06252 / +0.06320 | 12.0% | 92.0% | 0.0% | 1.000 | 45.5% |
| interaction last 0.2s | interaction last frame | +0.06217 / +0.06362 | 5.7% | 86.2% | 0.0% | 0.970 | 32.6% |
| ball DTW | ball no DTW | +0.05495 / +0.05415 | 5.2% | 87.8% | 86.3% | 1.000 | 32.1% |
| multi-agent DTW | multi-agent no DTW | +0.05247 / +0.05228 | 77.9% | 98.6% | 99.3% | 1.000 | 88.5% |
| interaction DTW | interaction no DTW | +0.04950 / +0.04844 | 10.1% | 87.4% | 72.5% | 0.998 | 33.0% |

- **No caching or configuration leak.** Each method builds its own distance object, whose feature
  cache is keyed by situation and holds only that method's rows; the rankings are computed in fresh
  worker processes per method. Nothing is cached on disk. Gains are computed from unrounded scores
  and written with `repr` in `grid.csv`.
- **DTW is almost lockstep.** Because the cost is divided by the number of frames, a warped path
  costs more than the diagonal unless the two situations are shifted in time, so DTW returns the
  lockstep distance for 86% (ball), 99% (multi-agent) and 73% (interaction) of pairs.
- Regression tests: `tests/core/application/evaluation/test_state_versus_path.py` (each setting's
  frame indices; a difference confined to frames 100-119 changes the last-1 s distance and not the
  last-0.2 s one; each cell's rows are the whole situation's last rows; distances are normalised
  across lengths) and `test_development_split.py` (the split rule reproduces D39's lists).

## Audit (2026-12-13)

`sanity_scripts/audit.py` in the record.

- **The arithmetic is right.** `ball/last_frame` was recomputed from scratch with numpy: the
  distance, the leave-one-match-out base rate, the forecast and the Brier score. It matches
  `grid.csv` to 10 decimals, base rate and retrieval, on all three targets.
- **No leakage found.** A situation is frames 0-124 of its possession, and the outcomes are read
  from frame 125 on (`segmentation/situations.py`, `cut_window`). Velocities look backward only,
  candidates come from other matches only, and each query's base rate leaves its own match out.
- **The final-third label is partly known at the query point.** In 18.3% of situations the ball
  is already in the final third at the 5 s mark, and every one of them is labelled "yes" (41.2%
  elsewhere). Part of every final-third gain is therefore reading where the ball is, which favours
  ball-only and the last frame. This is the territorial confound the supervisor anticipated.
- **The mean gain is mostly final third.** Final third is 75-87% of the summed gain: its effect is
  the largest, and the multi-class convention doubles a two-class Brier score. With final third
  halved (the usual binary Brier), the means are lower but in the same order: `end_state`
  +0.0436, `interaction/last_frame` +0.0389, `ball/last_frame` +0.0338, `ball/dtw_full` +0.0312.
- **Interaction on the last frame is half multi-agent.** 52.6% of situations have no carrier in
  their last frame, and a pair where either side has none drops the interaction terms. For most
  pairs the cell is therefore the multi-agent distance. Over a window the gaps average out; on one
  frame they do not.
- **DTW barely warps.** The path cost is divided by the number of frames, not by the path's
  length, so any warping adds cost, and the result equals lockstep for 73-99% of pairs. "With DTW
  against without" tests this DTW. It does not show that alignment in general is useless.
- **"Last frame" is not purely one frame.** The goalkeeper is identified, and players are required
  to be observed, over the whole 5 s window, and the closing speed looks 0.2 s back.
- **Ties.** For `ball/last_frame`, 93 of 4,507 queries (2%) have their 20th and 21st neighbours at
  exactly the same distance. They are broken by (match, id): deterministic, but arbitrary.
- **Selection and noise.** The best of 12 cells is optimistic by selection, no interval was
  computed, and differences of about 0.0015 were within the noise on 26 matches. `end_state` was
  designed on 26 of these 42 matches, and its scales use all 83 matches' tracking (no labels).

## Interpretation

Differences between similar distances of about 0.0015 or less were within the noise of a
match-level bootstrap on 26 development matches (`end_state_development.md`, section 1). No
interval was computed here, so none of the differences below is claimed to be significant, and
this experiment cannot say that history is noise: it compares unweighted windows only.

1. **Does the current ball state alone explain most of the gain?** Largely, yes. Ball-only on the
   last frame (+0.0593) beats every full-window cell of every measure (at most +0.0550) and is 93%
   of the best grid cell (+0.0636). On the final third, which is territorial, it is the best cell
   (+0.1530).
2. **Do players add value beyond the ball?** At the current state, a little: multi-agent on the last
   frame is +0.0039 above ball-only, all of it on next action (+0.0120) and possession end
   (+0.0044), while it loses on final third (-0.0047). Over the full window the players *lower* the
   gain (multi-agent +0.0525 against ball +0.0550 with DTW). The multi-agent features are positions
   only; velocities enter only through the interaction distance's closing speed.
3. **Do interaction features add value beyond multi-agent?** Not measurably: +0.0004 on the last
   frame, +0.0004 on the last 1 s, and -0.0030 over the full window with DTW.
4. **Does shortening the window help consistently?** Of the four grid settings, the last frame is
   the best for all three measures on all three targets (the one exception outside the grid:
   multi-agent's last 0.2 s is higher on next action, +0.0340 against +0.0333), and for multi-agent and interaction every step shorter
   helps (full, 1 s, 0.2 s, last frame). Ball-only is the exception on the way: its last 1 s
   (+0.0546) is below its full window with DTW (+0.0550), and only the last 0.2 s and the last frame
   are above it. The gain from shortening grows with the number of player features: +0.0044 for
   ball, +0.0107 for multi-agent and +0.0141 for interaction, full window with DTW to last frame.
5. **Does DTW help over aligned frames?** Barely: +0.0008 (ball), +0.0002 (multi-agent) and +0.0011
   (interaction) over the full window without DTW, and DTW gives the same distance as lockstep for
   most pairs. Both are below every short-window setting.
6. **End state against the simple last frames.** `end_state` (+0.0697) is above the best last-frame
   cell (interaction, +0.0636) by 0.0061 and above ball-only on the last frame by 0.0104, and it is
   the best method on every target. Part of that lead may come from its design on these same
   development matches, and from scales fitted on all matches' tracking (above).

Not done here (scope): a weighted history d = d_now + lambda * d_path, lambda or weight tuning,
bootstrap intervals over matches, query points at 10 and 15 s, and timing per query.
