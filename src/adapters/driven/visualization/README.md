# visualization

Matplotlib plots on a 105 x 68 m centre-origin pitch.

- `pitch.py`: `draw_pitch`; `retrieval_figure` for a query plus up to three retrieved
  situations (observed 5 s solid, continuation dashed); and `comparison_figure`, the query
  once and one row of up to three precedents per distance (`stratalign figure`)
- `calibration.py`: `evaluation_calibration(result)`, one reliability diagram per method for the
  final-third target of an `EvaluationResult`. `stratalign evaluate` draws it, and `run_records`
  saves it as `calibration.png`.

## Drawing one moment's precedents

```bash
uv run stratalign figure --match Sample_Game_1 --period 1 --at 12:34
```

draws the query at that moment and its three nearest precedents under each distance with
`comparison_figure`, and saves the PNG under `outputs/figures/` (see `src/adapters/driving/cli/README.md`).
