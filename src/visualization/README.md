# visualization

Matplotlib plots on a 105 x 68 m centre-origin pitch.

- `pitch.py`: `draw_pitch`, and `retrieval_figure` for a query plus up to three
  retrieved situations (observed 5 s solid, continuation dashed)
- `calibration.py`: `calibration_figure`, one reliability diagram per method from
  already-binned `ReliabilityCurve`s. `stratalign evaluate` uses it for
  `calibration.png`.

## Retrieval demo

```bash
uv run python -B scripts/demo_retrieval.py                     # default query
uv run python -B scripts/demo_retrieval.py --query-id Sample_Game_1-P2-0210-prefix5s
```

Loads Metrica Games 1 and 2, extracts 5 s situations, rotates each so the team
in possession attacks →, ranks Game 2 situations by ball DTW against a Game 1
query, and saves `outputs/demo_retrieval.png`.

Compare all three distance functions on the same query and corpus:

    uv run python -B scripts/compare_retrieval.py

Writes `outputs/compare_retrieval.png`: the query on the left, one row of top-3
neighbours per method.
