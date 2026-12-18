# E3. DTW ablation

**Does aligning situations with DTW improve the forecasts, compared with matching frame t to frame
t?**

E3 is E2 (the temporal window ablation, PR #264) run again without DTW. Everything else is
unchanged:

- **Situations:** every situation is still the first 5 s of a possession, with the same 7,415
  queries and labels as E1 and E2.
- **Windows:** the last 5, 4, 3, 2, 1 and 0.2 s and the last frame.
- **Methods:** ball only and ball + team shape.
- **Protocol:** leave one match out, k = 20, scored by Brier score and log-loss (lower is
  better).

The only difference is `band_frames`, which is 0 here and 10 (0.4 s) in E2:

- **With DTW (E2):** frames may be matched up to 0.4 s apart.
- **Without DTW (E3):** frame t of one situation is compared only with frame t of the other, and
  the frames' costs are averaged.

## What is compared

- **Configs:** each window has a folder `configs/last_<window>/` with `ball.json` and
  `ball_team_shape.json`. They are E2's configs with `"band_frames": 0`, including E2's
  `"feature_frames"` from 4 s down (D64).
- **Features:** ball only uses `ball_x` and `ball_y`. Ball + team shape adds `team_centroids`,
  `team_compactness` and `team_extent`.
- **How the two methods are run:**
  - `ball` is the built-in method with `--last-seconds ball=W --band-seconds ball=0`, as in E2,
    so that every run also compares ball + team shape with ball only. `ball.json` is the config
    that these flags produce (D53).
  - `ball_team_shape` runs from its config file.
- **Sanity check:** at the last frame there is nothing to align, so with and without DTW must give
  the same distance. E3's last-frame `scores.csv` and `comparisons.csv` are byte-identical to E2's.

## Reproduce

From the repository root, on the commit that added this folder:

```bash
# 1. The 73-match corpus, as in E1 (skip it if the corpus is already prepared)
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus

# 2. Seven evaluations, one per window (about 10 min in all with 14 workers)
OUT=outputs/experiments/e3 experiments/e3/run.sh
```

These runs used the corpus at `outputs/experiments/corpus`. They were first run on code `398aa0d`
(master `d2edb4c` plus these configs). The 5 s run was run again on `907e68b`, when the intervals
changed to resample whole matches (D63), with identical scores. The 4 s to 1-frame runs were run
again on `24bf198`, with team shape computed from the compared frames only (D64). `dirty: true`
in `evaluation.json` is the results being written into this tracked folder; no code was changed. Each run's exact command is in
`results/last_<window>/evaluation.json`.

## Files

- `configs/last_<window>/`: the two configs for each window.
- `run.sh`: the seven evaluations.
- `logs/last_<window>.log`: each run's output.
- `results/last_<window>/`: each run's `evaluation.json`, `run.json`, `scores.csv`,
  `comparisons.csv` and `calibration.png`.
- `summary.csv`: E3's scores and its ball + team shape − ball only differences, beside E2's DTW
  scores, at k = 20, for both metrics. It gathers the numbers in this README.

## Results: with DTW (E2) against without DTW (E3)

The tables give Brier scores at k = 20. Each Δ is the change from removing DTW, that is E3 minus
E2. A positive Δ means DTW helped.

**next_action** (base rate 0.413)

| Window | Ball, DTW | Ball, no DTW | Δ | Ball + shape, DTW | Ball + shape, no DTW | Δ |
|---|---|---|---|---|---|---|
| 5 s | 0.3852 | 0.3861 | +0.0009 | 0.3854 | 0.3859 | +0.0005 |
| 4 s | 0.3865 | 0.3877 | +0.0012 | 0.3845 | 0.3843 | −0.0002 |
| 3 s | 0.3856 | 0.3863 | +0.0007 | 0.3813 | 0.3816 | +0.0003 |
| 2 s | 0.3829 | 0.3856 | +0.0026 | 0.3795 | 0.3795 | +0.0000 |
| 1 s | 0.3816 | 0.3842 | +0.0025 | 0.3767 | 0.3767 | +0.0000 |
| 0.2 s | 0.3880 | 0.3880 | +0.0001 | 0.3710 | 0.3710 | +0.0000 |
| 1 frame | 0.3874 | 0.3874 | 0 | 0.3686 | 0.3686 | 0 |

**possession_end** (base rate 0.524)

| Window | Ball, DTW | Ball, no DTW | Δ | Ball + shape, DTW | Ball + shape, no DTW | Δ |
|---|---|---|---|---|---|---|
| 5 s | 0.5248 | 0.5241 | −0.0008 | 0.5249 | 0.5254 | +0.0005 |
| 4 s | 0.5249 | 0.5253 | +0.0004 | 0.5244 | 0.5245 | +0.0001 |
| 3 s | 0.5235 | 0.5229 | −0.0006 | 0.5225 | 0.5230 | +0.0004 |
| 2 s | 0.5229 | 0.5236 | +0.0007 | 0.5202 | 0.5203 | +0.0001 |
| 1 s | 0.5214 | 0.5224 | +0.0010 | 0.5193 | 0.5193 | +0.0000 |
| 0.2 s | 0.5212 | 0.5213 | +0.0000 | 0.5147 | 0.5147 | +0.0000 |
| 1 frame | 0.5226 | 0.5226 | 0 | 0.5144 | 0.5144 | 0 |

**final_third** (base rate 0.499)

| Window | Ball, DTW | Ball, no DTW | Δ | Ball + shape, DTW | Ball + shape, no DTW | Δ |
|---|---|---|---|---|---|---|
| 5 s | 0.3672 | 0.3701 | +0.0028 | 0.3768 | 0.3772 | +0.0003 |
| 4 s | 0.3661 | 0.3686 | +0.0025 | 0.3718 | 0.3724 | +0.0006 |
| 3 s | 0.3641 | 0.3651 | +0.0010 | 0.3691 | 0.3694 | +0.0002 |
| 2 s | 0.3611 | 0.3635 | +0.0025 | 0.3676 | 0.3678 | +0.0002 |
| 1 s | 0.3610 | 0.3604 | −0.0006 | 0.3637 | 0.3637 | +0.0000 |
| 0.2 s | 0.3613 | 0.3613 | −0.0001 | 0.3569 | 0.3569 | +0.0000 |
| 1 frame | 0.3602 | 0.3602 | 0 | 0.3561 | 0.3561 | 0 |

Log-loss tells the same story; it is in `summary.csv`.

### Ball + team shape against ball only, without DTW

Each Δ is ball + team shape minus ball only, in Brier score, with its 95% paired-bootstrap
interval, which resamples whole matches (D63). **Bold** marks an interval that excludes zero.

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | −0.0002 [−0.0044, +0.0039] | +0.0013 [−0.0034, +0.0059] | **+0.0071 [+0.0016, +0.0130]** |
| 4 s | −0.0033 [−0.0082, +0.0019] | −0.0008 [−0.0056, +0.0040] | +0.0039 [−0.0017, +0.0098] |
| 3 s | −0.0047 [−0.0101, +0.0006] | +0.0001 [−0.0053, +0.0055] | +0.0042 [−0.0017, +0.0100] |
| 2 s | **−0.0061 [−0.0112, −0.0013]** | −0.0033 [−0.0091, +0.0020] | +0.0043 [−0.0017, +0.0098] |
| 1 s | **−0.0075 [−0.0131, −0.0021]** | −0.0031 [−0.0086, +0.0027] | +0.0033 [−0.0025, +0.0087] |
| 0.2 s | **−0.0171 [−0.0222, −0.0117]** | **−0.0066 [−0.0118, −0.0013]** | −0.0044 [−0.0096, +0.0008] |
| 1 frame | **−0.0188 [−0.0241, −0.0137]** | **−0.0082 [−0.0139, −0.0025]** | −0.0041 [−0.0097, +0.0017] |

### Intervals over matches (D63)

The intervals resample whole matches, because situations from one match are not independent.
They were first computed by resampling single situations. The change widens them only slightly,
and no difference in the table above changes its verdict. Three log-loss comparisons in
`summary.csv` and `comparisons.csv` do:

- Ball only against the base rate, on `next_action`, without DTW: at 5 s (−0.0154
  [−0.0323, +0.0011]) and at 3 s (−0.0168 [−0.0331, +0.0001]), the gain is no longer clear.
- Ball + team shape against ball only, on `final_third` at 2 s: its log-loss is no longer clearly
  worse (+0.0069 [−0.0002, +0.0138]).

### Team shape from the compared frames only (D64)

As in E2, from 4 s down `ball_team_shape.json` sets `"feature_frames"` to the window, so team
shape is computed from the compared frames alone, and the goalkeepers are found in those frames.
The earlier runs, which computed it from the whole 5 s, are replaced. Ball + team shape's Brier
score moves by at most 0.0001, ball only is unchanged, and no verdict changes.

## What it shows

1. **DTW makes almost no difference.**
   - Removing it changes no Brier score by more than 0.003, against differences of up to 0.019
     between the representations (E2) and of up to 0.13 between retrieval and the base rate (E1).
   - For ball + team shape, every change is 0.0007 or less.
   - At 0.2 s the window is about as short as the band, and both methods agree to four decimals.
   - From 1 s down, ball + team shape's scores also agree to four decimals.
2. **What little DTW does, it does for ball only.**
   - With 1 to 5 s compared, DTW lowers ball only's Brier score on `next_action` by 0.0007 to
     0.0026. On `final_third` it lowers it by 0.0010 to 0.0028 for 2 to 5 s, and makes it 0.0006
     worse at 1 s.
   - On `possession_end`, DTW makes ball only better at some windows and worse at others, by at
     most 0.001.
   - Letting the ball's path shift in time helps a little. Team shape, which changes slowly, gains
     nothing from it.
3. **E2's conclusion holds without DTW.**
   - Team shape helps only when the end of the situation is compared: from 2 s down on
     `next_action`, and from 0.2 s down on `possession_end`.
   - It hurts on `final_third` when the whole situation is compared.
   - The best configuration on every target is still ball + team shape at the last frame. It
     involves no alignment, so it is the same with or without DTW.
4. **For the paper:** at 5 s, DTW is not what makes ball-only retrieval work. The gains over the
   base rate come from *which* frames are compared and *what* is in them, not from how the frames
   are aligned.

### Caveats

- **The DTW comparisons are not tested for significance.** E2 and E3 are separate runs, so their
  differences (the Δ columns above) have no paired-bootstrap interval. They are all small next to
  the intervals of a comparison between methods, which are about ±0.005. A paired test would run
  both bands in one evaluation.
- **The other caveats are E2's.** The window is chosen and reported on the same 73 matches. There
  are many intervals, with no correction for multiplicity.
