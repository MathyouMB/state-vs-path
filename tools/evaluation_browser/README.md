# evaluation_browser

A local web tool for reading the results of `stratalign evaluate` (`outputs/evaluation/`):
scores by k, the planned comparisons with their intervals, calibration and the run's
settings, with the D8 rerun without SoccerTrack alongside.

```bash
uv run python -m evaluation_browser                  # http://127.0.0.1:8766/
uv run python -m evaluation_browser --open           # and open it in a browser
uv run python -m evaluation_browser --results other/evaluation --port 9000
```

Run it from the repository root, so the default `outputs/evaluation` is found. Like the
corpus browser, it needs no dependencies beyond the project's own: a standard-library HTTP
server and a plain HTML/JavaScript page, with no build step. Its default port (8766) is
one above the corpus browser's, so both can run at once.

## Runs

A **run** is the folder `stratalign evaluate` wrote, or any folder directly inside it, that
holds a `scores.csv`. The top folder is the run `all` ("All datasets"); a subfolder is
called by its name, so `without_soccertrack/` is "Without SoccerTrack". Each run may also
have `comparisons.csv`, `calibration.png` and `run.json`; the page shows what is there.
Files are read on every request, so a new evaluation shows up when the page is reloaded.

## The page

- **Runs** on the left, each with its match and situation count.
- **Header**: the target (next action, possession end, final third) and the metric
  (Brier score or log-loss). Lower scores are better throughout.
- **Tiles**: the base rate's score, the best method at the primary k, and for each
  baseline how many methods beat it (95% interval wholly below zero).
- **Score by k**: one line per method, the base rate dashed, the primary k (where the
  comparisons are made) shaded. Hover for every value at a k; click a method in the legend
  to hide it, hover it to highlight its line.
- **Scores at k**: the same numbers as a table, for any k, sorted by the selected metric.
- **Planned comparisons**: a forest plot of each comparison in `comparisons.csv` (mean
  difference, method minus baseline, and its bootstrap interval), grouped by baseline, each
  group on its own axis. *Better*/*Worse* means the interval excludes zero, *Inconclusive*
  that it does not. **Overlay** draws another run's interval (hollow, dashed) under each
  row, which is how D8's with/without-SoccerTrack check is read.
- **Calibration**: the run's `calibration.png`.
- **Run details** on the right, from `run.json`: situations and matches per dataset, the
  situations left out and why, the settings, and the ranking time per method.
- **Keys**: `1`–`3` target, `B`/`L` metric, `[`/`]` k for the table, `J`/`K` next or
  previous run, `O` overlay on or off, `R`/`D` hide or show the run list and the details
  (also the buttons at either end of the header; remembered in this browser).
- The address bar keeps the run and the view (`#/all?target=final_third&metric=brier&k=20&vs=without_soccertrack`).

## Code

- `results.py`: what is served. `Results` finds the runs and reads one run's files into
  plain data. CSV numbers are parsed (empty cells and NaN become `null`, since JSON has no
  NaN); `target`, `method`, `metric` and `baseline` stay text.
- `server.py`: the HTTP routes (listed at the top of the file). A request can only reach a
  run that `Results.runs` found, and only files directly in `static/`.
- `__main__.py`: the command line.
- `static/`: the page (`index.html`, `style.css`, `app.js`). The styling follows the corpus
  browser's. Method colours are fixed by the order of `config.methods` in `run.json`, so a
  method keeps its colour across targets, metrics and runs.

Tests are in `tests/evaluation_browser/`.

## Checks

As for the corpus browser: `tools/` is linted and formatted by ruff, and its tests run with
the suite, but it is **not** yet covered by mypy or the import contracts (D13). It passes
`uv run mypy tools/evaluation_browser` when run by hand.
