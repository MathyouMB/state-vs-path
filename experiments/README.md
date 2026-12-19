# Experiments: key results

The headline figures and tables of each experiment, as the paper reports them. Methods, commands
and caveats are in each experiment's own README.

- **Data:** 73 matches (Metrica 2, IDSSE 7, PFF 64), 7,415 situations, each the first 5 s of a
  possession. E1–E3 use all 73 matches; E4 selects on the development partition (37 matches) and
  reports on the test partition (36).
- **Protocol:** leave one match out, k = 20.
- **Metrics:** Brier skill score, BSS = 1 − Brier / base-rate Brier, and log-loss gain,
  ΔLL = base-rate log-loss − log-loss. Higher is better for both; zero is the global base rate.
- **Intervals:** 95% paired bootstrap over whole matches (D63). **Bold** in a difference table
  means the interval excludes zero; in a score table it marks the best value in its column.

## E1. Representation comparison ([README](e1/README.md))

Full 5 s window, with DTW.

| Method | Next action | Poss. end | Final third |
|---|---|---|---|
| *Brier skill score* | | | |
| Base rate | 0.000 | 0.000 | 0.000 |
| Play2Vec | 0.034 | −0.015 | 0.210 |
| Ball-only | 0.068 | −0.001 | 0.264 |
| Ball + shape | 0.068 | −0.002 | 0.245 |
| *Log-loss gain* | | | |
| Base rate | 0.000 | 0.000 | 0.000 |
| Play2Vec | −0.008 | −0.062 | 0.117 |
| Ball-only | 0.018 | −0.058 | 0.154 |
| Ball + shape | 0.014 | −0.053 | 0.141 |

## E2. Temporal window ([README](e2/README.md))

![E2, Brier skill by temporal window](figures/e2_windows.png)

Brier skill score (%), B: ball-only, B+S: ball with team shape:

| Window | Next action B | B+S | Poss. end B | B+S | Final third B | B+S |
|---|---|---|---|---|---|---|
| 5 s | 6.80 | 6.77 | −0.14 | −0.15 | 26.42 | 24.50 |
| 4 s | 6.49 | 6.97 | −0.16 | −0.05 | 26.65 | 25.51 |
| 3 s | 6.72 | 7.76 | 0.11 | 0.30 | 27.05 | 26.05 |
| 2 s | 7.35 | 8.20 | 0.23 | 0.75 | 27.66 | 26.34 |
| 1 s | **7.67** | 8.86 | 0.52 | 0.92 | 27.67 | 27.14 |
| 0.2 s | 6.14 | 10.25 | **0.55** | 1.80 | 27.61 | 28.50 |
| 1 frame | 6.27 | **10.83** | 0.29 | **1.85** | **27.83** | **28.66** |

Log-loss gain:

| Window | Next action B | B+S | Poss. end B | B+S | Final third B | B+S |
|---|---|---|---|---|---|---|
| 5 s | 0.018 | 0.014 | −0.058 | −0.053 | 0.154 | 0.141 |
| 4 s | 0.019 | 0.008 | −0.054 | −0.061 | 0.158 | 0.147 |
| 3 s | 0.022 | 0.021 | **−0.047** | −0.064 | 0.161 | 0.151 |
| 2 s | **0.028** | 0.031 | −0.053 | −0.056 | 0.165 | 0.155 |
| 1 s | 0.025 | 0.036 | −0.049 | −0.059 | 0.168 | 0.160 |
| 0.2 s | 0.013 | 0.041 | −0.049 | −0.054 | 0.168 | 0.170 |
| 1 frame | 0.019 | **0.049** | −0.055 | **−0.050** | **0.170** | **0.171** |

## E3. DTW ablation ([README](e3/README.md))

The effect of DTW, DTW − no DTW; positive values favour DTW.

![E3, change in Brier skill from DTW](figures/e3_dtw.png)

Brier skill score (percentage points):

| Window | Next action B | B+S | Poss. end B | B+S | Final third B | B+S |
|---|---|---|---|---|---|---|
| 5 s | 0.21 | 0.12 | −0.15 | 0.10 | 0.57 | 0.07 |
| 4 s | 0.28 | −0.05 | 0.07 | 0.03 | 0.49 | 0.13 |
| 3 s | 0.18 | 0.08 | −0.12 | 0.08 | 0.20 | 0.05 |
| 2 s | 0.64 | 0.01 | 0.13 | 0.02 | 0.49 | 0.04 |
| 1 s | 0.61 | 0.00 | 0.19 | 0.00 | −0.12 | 0.00 |
| 0.2 s | 0.02 | 0.00 | 0.01 | 0.00 | −0.01 | 0.00 |
| 1 frame | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Log-loss gain:

| Window | Next action B | B+S | Poss. end B | B+S | Final third B | B+S |
|---|---|---|---|---|---|---|
| 5 s | 0.003 | 0.001 | −0.006 | 0.002 | 0.003 | 0.000 |
| 4 s | 0.006 | −0.001 | −0.001 | −0.001 | 0.003 | 0.001 |
| 3 s | 0.005 | 0.000 | −0.002 | 0.000 | 0.001 | 0.000 |
| 2 s | 0.005 | 0.000 | −0.002 | 0.001 | 0.003 | 0.000 |
| 1 s | 0.007 | 0.000 | 0.003 | 0.000 | −0.001 | 0.000 |
| 0.2 s | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 frame | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## E4. Feature groups by temporal representation ([README](e4/README.md))

### Category and feature-group contributions (development)

Change in mean Brier skill when each tactical category is added to ball position (N/A: not
eligible for the instantaneous state):

![E4, categories](figures/e4_a.png)

Each feature group added to ball position, reduction in Brier score (×10⁻³; dashes mark
ineligible groups) and change in log-loss gain:

![E4, feature groups, Brier](figures/e4b_brier.png)
![E4, feature groups, log-loss](figures/e4b_losloss.png)

### Forward selection (development)

![E4, forward selection](figures/e4c.png)

Selection order (dashes: not selected):

| Feature group | Instantaneous | History-augmented | Trajectory |
|---|---|---|---|
| Ball position | 1 | 1 | 1 |
| Around-ball context | 2 | 2 | 2 |
| Pitch context | 3 | – | – |
| Team motion | – | 3 | 3 |

### Overall performance (test)

| Representation | Brier skill (%) Action | End | Third | Log-loss gain Action | End | Third |
|---|---|---|---|---|---|---|
| *Baselines* | | | | | | |
| Base rate | 0.0 | 0.0 | 0.0 | 0.000 | **0.000** | 0.000 |
| Play2Vec | 2.3 | −2.7 | 19.5 | −0.013 | −0.093 | 0.108 |
| Ball-only | 6.4 | −1.2 | 23.6 | 0.011 | −0.067 | 0.136 |
| Ball-only (normalized state) | 5.7 | 0.8 | 25.3 | 0.005 | −0.041 | 0.154 |
| Ball + shape | 6.7 | −0.6 | 22.4 | 0.009 | −0.063 | 0.128 |
| *All eligible feature groups* | | | | | | |
| Instantaneous | 11.6 | 1.7 | 25.6 | 0.054 | −0.051 | 0.151 |
| History-augmented | 11.6 | **3.2** | **29.0** | 0.053 | −0.038 | **0.172** |
| Trajectory | 8.2 | −0.2 | 24.4 | 0.006 | −0.053 | 0.142 |
| *Selected feature groups* | | | | | | |
| Instantaneous | 10.6 | 1.8 | 27.4 | 0.041 | −0.056 | 0.165 |
| History-augmented | **11.8** | 2.8 | 27.8 | **0.066** | −0.018 | 0.163 |
| Trajectory | 7.2 | 0.1 | 25.4 | 0.009 | −0.045 | 0.147 |

### State versus trajectory, matched feature compositions (test)

![E4, matched compositions](figures/e4_matched.png)

Mean Brier skill (%), with the difference and its interval in percentage points:

| Features | State | Trajectory | Δ | 95% CI |
|---|---|---|---|---|
| Ball position | 10.59 | 9.80 | +0.79 | [−0.07, 1.63] |
| Ball + shape | 12.79 | 9.53 | **+3.26** | [2.37, 4.13] |
| All T1 | 12.96 | 10.12 | **+2.84** | [2.01, 3.61] |
| Selected T1 | 13.24 | 10.75 | **+2.49** | [1.66, 3.28] |
| Selected T1+T2 | 14.15 | 10.94 | **+3.21** | [2.43, 4.00] |

Per target, state − trajectory (bold: a positive difference whose interval excludes zero):

| Features | Brier skill (pp) Action | End | Third | Log-loss gain Action | End | Third |
|---|---|---|---|---|---|---|
| Ball position | −0.94 | **+1.83** | **+1.49** | −0.007 | +0.020 | **+0.016** |
| Ball + shape | **+3.40** | **+2.21** | **+4.17** | **+0.036** | −0.004 | **+0.030** |
| All T1 | **+4.09** | **+1.75** | **+2.67** | **+0.043** | +0.001 | **+0.018** |
| Selected T1 | **+2.20** | **+1.60** | **+3.67** | +0.009 | −0.006 | **+0.028** |
| Selected T1+T2 | **+4.55** | **+2.70** | **+2.38** | **+0.057** | **+0.027** | **+0.016** |

### Motion and history added to the selected instantaneous state (test)

![E4, motion and history](figures/e4_motion.png)

Change in Brier skill (percentage points) and in log-loss gain:

| Additional features | Brier skill Action | End | Third | Mean | Log-loss gain Action | End | Third |
|---|---|---|---|---|---|---|---|
| Ball motion | **+1.42** | +1.28 | +0.09 | **+0.93** | **+0.018** | +0.025 | −0.001 |
| Team motion | +0.87 | **+1.48** | +0.92 | **+1.09** | **+0.016** | **+0.032** | +0.004 |
| Carrier motion | +1.10 | **+1.36** | +0.51 | **+0.99** | **+0.012** | **+0.026** | +0.002 |
| Player speed | −0.05 | +0.81 | +0.26 | +0.34 | +0.004 | **+0.022** | +0.001 |
| Closing speed | −0.13 | +0.02 | −0.47 | −0.19 | −0.004 | −0.001 | −0.003 |
| All T2 | +0.97 | **+1.51** | −0.02 | +0.82 | +0.015 | +0.028 | −0.004 |
| All T3 | +0.23 | −0.19 | −0.97 | −0.31 | −0.002 | +0.016 | −0.008 |
| All T2+T3 | +1.17 | +0.16 | −1.50 | −0.06 | +0.009 | +0.024 | **−0.014** |
