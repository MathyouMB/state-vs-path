# E2. Temporal window ablation

**How much of a situation should be compared, and does the answer change whether team shape
helps?**

E2 is E1 (`experiments/e1/`, RQ1) repeated with a shrinking temporal window, for ball only and
ball + team shape.

- **What stays the same:** every situation is still the first 5 s of a possession, and the
  outcomes being forecast are the same. The 7,415 queries and their labels are identical in every
  run.
- **What changes:** only how much of each situation's *end* the distance compares.
  - In the 5 s run the whole situation is compared along a DTW path; this is E1.
  - With a window of 1 frame, the two situations' final frames are compared directly.
- **Comparisons:** every method uses leave one match out and k = 20. Forecasts are scored by Brier
  score and log-loss, where lower is better.

## What is compared

| Window | Last frames (25 Hz) | Configs |
|---|---|---|
| 5 s (whole situation) | 125 | [`configs/last_5s/`](configs/last_5s) |
| 4 s | 100 | [`configs/last_4s/`](configs/last_4s) |
| 3 s | 75 | [`configs/last_3s/`](configs/last_3s) |
| 2 s | 50 | [`configs/last_2s/`](configs/last_2s) |
| 1 s | 25 | [`configs/last_1s/`](configs/last_1s) |
| 0.2 s | 5 | [`configs/last_0.2s/`](configs/last_0.2s) |
| 1 frame | 1 | [`configs/last_1frame/`](configs/last_1frame) |

- **The configs:** each folder holds `ball.json` and `ball_team_shape.json`. They are E1's configs
  with `time.last_frames` set to the window, and they keep the same features.
  - Ball only: `ball_x` and `ball_y`.
  - Ball + team shape: the ball, `team_centroids`, `team_compactness` and `team_extent`.
- **DTW settings:** DTW keeps its 10-frame band (0.4 s) at every window.
  - At 0.2 s the band is wider than the window, so the alignment is unconstrained.
  - At 1 frame there is nothing left to align.
- **How `ball` is run:** each run uses the built-in `ball` method with `--last-seconds ball=W`, so
  the comparison against ball only is drawn for each window. A config cannot share a built-in
  method's name, so `ball.json` cannot itself be passed to `--distance-specs`. It is the config
  that this flag runs (D53): `--last-seconds` sets the same `last_frames`.
- **How `ball_team_shape` is run:** it comes from its config file, given to `--distance-specs`.
- **Sanity check:** the 5 s run reproduces E1 to every digit.

## Reproduce

From the repository root, on the commit that added this folder:

```bash
# 1. The 73-match corpus, as in E1 (skip if already prepared)
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus

# 2. Seven evaluations, one per window (about 15 min in all with 14 workers)
OUT=outputs/experiments/e2 experiments/e2/run.sh
```

- **What `run.sh` runs:** one `svp evaluate` per window. The full command of each run is
  also recorded in `results/last_<window>/evaluation.json`.
- **The runs here:** they used the corpus at `outputs/experiments/corpus`. They were first run
  on code `f1d6a89` (master `d2edb4c` plus these configs), and run again on `907e68b`, when the
  intervals changed to resample whole matches (D63). These are the second runs' results. The
  scores are identical in both, and only the intervals differ. `dirty: true` in
  `evaluation.json` is the results being written into this tracked folder; no code was changed.

## Files

- `configs/last_<window>/`: the two configs for each window.
- `run.sh`: the seven evaluations.
- `logs/last_<window>.log`: the output of each run.
- `results/last_<window>/`:
  - `evaluation.json`: the command, the commit and the settings.
  - `run.json`
  - `scores.csv`: every method, target and k.
  - `comparisons.csv`: the paired-bootstrap differences, resampling whole matches.
  - `calibration.png`
- `summary.csv`: the table below, gathered from the results, at k = 20.

## Results

These are Brier scores at k = 20, where lower is better. Δ is ball + team shape minus ball only,
with its 95% paired-bootstrap interval, which resamples whole matches (D63). **Bold** marks a difference whose interval excludes zero.

**next_action** (n = 7,415; base rate 0.413)

| Window | Ball | Ball + team shape | Δ (Brier) | Δ (log-loss) |
|---|---|---|---|---|
| 5 s | 0.3852 | 0.3854 | +0.0001 [−0.0042, +0.0049] | +0.0043 [−0.0107, +0.0211] |
| 4 s | 0.3865 | 0.3845 | −0.0020 [−0.0070, +0.0032] | +0.0110 [−0.0057, +0.0271] |
| 3 s | 0.3856 | 0.3812 | −0.0043 [−0.0096, +0.0012] | +0.0006 [−0.0150, +0.0168] |
| 2 s | 0.3829 | 0.3794 | −0.0036 [−0.0090, +0.0015] | −0.0028 [−0.0179, +0.0124] |
| 1 s | 0.3816 | 0.3766 | −0.0050 [−0.0112, +0.0010] | −0.0111 [−0.0294, +0.0057] |
| 0.2 s | 0.3880 | 0.3709 | **−0.0171 [−0.0222, −0.0119]** | **−0.0276 [−0.0436, −0.0120]** |
| 1 frame | 0.3874 | **0.3685** | **−0.0189 [−0.0241, −0.0137]** | **−0.0301 [−0.0447, −0.0154]** |

**possession_end** (n = 7,380; base rate 0.524)

| Window | Ball | Ball + team shape | Δ (Brier) | Δ (log-loss) |
|---|---|---|---|---|
| 5 s | 0.5248 | 0.5249 | +0.0001 [−0.0048, +0.0048] | −0.0050 [−0.0235, +0.0128] |
| 4 s | 0.5249 | 0.5244 | −0.0006 [−0.0056, +0.0042] | +0.0076 [−0.0110, +0.0245] |
| 3 s | 0.5235 | 0.5225 | −0.0011 [−0.0067, +0.0046] | **+0.0175 [+0.0016, +0.0337]** |
| 2 s | 0.5229 | 0.5201 | −0.0028 [−0.0085, +0.0028] | +0.0030 [−0.0156, +0.0211] |
| 1 s | 0.5214 | 0.5193 | −0.0021 [−0.0076, +0.0037] | +0.0101 [−0.0051, +0.0275] |
| 0.2 s | 0.5212 | 0.5146 | **−0.0066 [−0.0118, −0.0012]** | +0.0052 [−0.0143, +0.0241] |
| 1 frame | 0.5226 | **0.5144** | **−0.0082 [−0.0139, −0.0024]** | −0.0049 [−0.0267, +0.0161] |

**final_third** (n = 7,414; base rate 0.499)

| Window | Ball | Ball + team shape | Δ (Brier) | Δ (log-loss) |
|---|---|---|---|---|
| 5 s | 0.3672 | 0.3768 | **+0.0096 [+0.0037, +0.0156]** | **+0.0135 [+0.0060, +0.0213]** |
| 4 s | 0.3661 | 0.3718 | +0.0056 [−0.0000, +0.0115] | **+0.0102 [+0.0036, +0.0173]** |
| 3 s | 0.3641 | 0.3690 | +0.0049 [−0.0007, +0.0105] | **+0.0090 [+0.0019, +0.0161]** |
| 2 s | 0.3611 | 0.3676 | **+0.0065 [+0.0007, +0.0121]** | **+0.0093 [+0.0025, +0.0162]** |
| 1 s | 0.3610 | 0.3637 | +0.0026 [−0.0031, +0.0082] | **+0.0075 [+0.0002, +0.0148]** |
| 0.2 s | 0.3613 | 0.3568 | −0.0045 [−0.0097, +0.0008] | −0.0020 [−0.0084, +0.0045] |
| 1 frame | 0.3602 | **0.3561** | −0.0041 [−0.0096, +0.0017] | −0.0012 [−0.0080, +0.0061] |

All the k values (5, 10, 20, 40) and the comparisons against the base rate are in
`results/last_<window>/`.

### Intervals over matches (D63)

The intervals resample whole matches, because situations from one match are not independent.
They were first computed by resampling single situations. The change widens them only slightly,
and no difference in the tables above changes its verdict. The one verdict that changes is E1's:
at 5 s, ball + team shape's log-loss gain over the base rate on `next_action` is no longer clear.

## What it shows

1. **Whether team shape helps depends on the window.**
   - When the whole 5 s path is compared (E1), team shape adds nothing on `next_action` and
     `possession_end` and hurts on `final_third`.
   - When only the end of the situation is compared, it helps. At the last 0.2 s or the last frame,
     ball + team shape beats ball only significantly on `next_action`, for both Brier and
     log-loss, and on `possession_end` for Brier.
   - Its harm on `final_third` shrinks as the window narrows and becomes a small, non-significant
     gain.
   - The effect grows steadily as the window narrows. The largest jump is between 1 s and 0.2 s.
2. **Ball + team shape at the last frame is the best of the 14 configurations on all three
   targets.**
   - On `possession_end`, ball + team shape at 0.2 s and at the last frame are the only
     configurations whose Brier score beats the base rate significantly. At the last frame the
     difference is −0.0097 [−0.0154, −0.0040].
   - On `possession_end` every configuration's log-loss is still worse than the base rate's: 1.042
     against 0.991 at the last frame.
3. **Ball only depends little on the window.** Its Brier score moves by at most about 0.007 on any
   target. It improves slightly from 5 s down to about 1 s. Below 1 s it gets slightly worse on
   `next_action` and stays level on the other two targets.
4. **What this suggests:** team shape describes the *state* of play, and its value lies in the
   present arrangement of the teams.
   - Aligning the whole 5 s of shape along a DTW path mixes in older states.
   - It also lets the shape features outweigh the ball's position.
   - This agrees with the state-versus-path grid (D47) and with `end_state`, which compares only a
     situation's last frames.

### Caveats

- **The window was not chosen on held-out data.** It is picked from the same 73 matches it is
  reported on, so the best window's score is a little optimistic. A clean figure would choose the
  window on the 37 development matches and report it on the 36 test matches (D39, D57).
- **Many intervals.** Each interval is a single comparison: 7 windows × 3 targets × 2 metrics, with
  no correction for multiplicity. The pattern across windows is the finding, more than any single
  interval.
