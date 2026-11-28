# evaluation_browser

A local web tool for reading the results of `stratalign evaluate`: every evaluation in
`outputs/evaluations/`, newest first, each with its runs (the run on every chosen dataset,
and the D8 rerun without SoccerTrack). For each run: scores by k, the planned comparisons
with their intervals, calibration and its settings. Any two runs, from the same
evaluation or different ones, can be overlaid.

```bash
uv run python -m evaluation_browser                  # http://127.0.0.1:8766/
uv run python -m evaluation_browser --open           # and open it in a browser
uv run python -m evaluation_browser --results outputs/evaluation   # one older evaluation
uv run python -m evaluation_browser --results other/evaluations --port 9000
```

Run it from the repository root, so the default `outputs/evaluations` is found. Like the
corpus browser, it needs no dependencies beyond the project's own: a standard-library HTTP
server and a plain HTML/JavaScript page, with no build step. Its default port (8766) is
one above the corpus browser's, so both can run at once.

## Evaluations and runs

An **evaluation** is one timestamped folder `stratalign evaluate` wrote, such as
`outputs/evaluations/2026-11-28_10-15-02_full/`: any folder directly inside `--results`
that has an `evaluation.json` or a `scores.csv`. They are listed newest first, by the
`started_at` in `evaluation.json` (else by folder name). The sidebar shows each one's
`--name` (or its folder name), when it started, its datasets and methods, and a pill
when it is still running, failed, was interrupted, or ran with uncommitted changes. An
evaluation that is still running shows up before any of its runs have finished.

A **run** is a folder of results within an evaluation: the evaluation folder itself
(`all`, "All datasets") and any folder directly inside it that holds a `scores.csv`, so
`without_soccertrack/` is "Without SoccerTrack". A run's ID is `<evaluation>/<run>`; the
page sends it URL-encoded. Each run may also have `comparisons.csv`, `calibration.png`
and `run.json`; the page shows what is there.

`--results` may instead point at a single evaluation's folder (one that has its own
`scores.csv` or `evaluation.json`, such as the older `outputs/evaluation/`). Its runs then
keep the short IDs `all` and `without_soccertrack`.

Files are read on every request, so a new evaluation shows up when the page is reloaded.

## The page

- **Evaluations** on the left, newest first, each with its runs and their match and
  situation counts.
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
  row, which is how D8's with/without-SoccerTrack check is read. The picker lists every
  run of every evaluation, so two evaluations can be compared the same way.
- **Calibration**: the run's `calibration.png`.
- **Run details** on the right. First the evaluation, from `evaluation.json`: its name,
  folder, status, start and end time, duration, git commit and branch (and whether the
  working tree had uncommitted changes), package versions, any error, and the command.
  Then the run, from `run.json`: situations and matches per dataset, the situations left
  out and why, the settings, and the ranking time per method.
- **Keys**: `1`–`3` target, `B`/`L` metric, `[`/`]` k for the table, `J`/`K` next or
  previous run, `O` overlay on or off, `R`/`D` hide or show the run list and the details
  (also the buttons at either end of the header; remembered in this browser).
- The address bar keeps the run and the view (`#/all?target=final_third&metric=brier&k=20&vs=without_soccertrack`).

## Code

- `results.py`: what is served. `Results` finds the evaluations and their runs, and reads
  one run's files (and its evaluation's `evaluation.json`) into plain data. CSV numbers are parsed (empty cells and NaN become `null`, since JSON has no
  NaN); `target`, `method`, `metric` and `baseline` stay text.
- `server.py`: the HTTP routes (listed at the top of the file). A request can only reach a
  run that `Results.runs` found, and only files directly in `static/`.
- `__main__.py`: the command line.
- `static/`: the page (`index.html`, `style.css`, `app.js`). The styling follows the corpus
  browser's. Method colours are fixed by the order of `config.methods`, then `config.classifiers`, in `run.json`, so a
  method keeps its colour across targets, metrics and runs.

Tests are in `tests/evaluation_browser/`.

## Checks

As for the corpus browser: `tools/` is linted and formatted by ruff, and its tests run with
the suite, but it is **not** yet covered by mypy or the import contracts (D13). It passes
`uv run mypy tools/evaluation_browser` when run by hand.
