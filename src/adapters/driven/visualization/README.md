# visualization

Matplotlib plots on a 105 x 68 m centre-origin pitch.

- `pitch.py`: `draw_pitch`, and `comparison_figure`, the query once and one row of up to three
  precedents per distance (observed 5 s solid, continuation dashed; `stratalign figure`)
- `calibration.py`: `evaluation_calibration(result)`, one reliability diagram per method for the
  final-third target of an `EvaluationResult`. `stratalign evaluate` draws it, and `run_records`
  saves it as `calibration.png`.

- `ablation.py`: `ablation_figures`, E4's figures (D59) from its result rows: category
  contribution bars (E4a), feature group heatmaps on a diverging scale centred at zero (E4b) and
  forward selection curves (E4c). Unsupported and ineligible cells are marked, never drawn as zero.
  The figures take the configurations to show: E4's three, or the corrected A beside E4's B and C
  (D60).

## Drawing one moment's precedents

```bash
uv run stratalign figure --match Sample_Game_1 --period 1 --at 12:34
```

draws the query at that moment and its three nearest precedents under each distance with
`comparison_figure`, and saves the PNG under `outputs/figures/` (see `src/adapters/driving/cli/README.md`).
