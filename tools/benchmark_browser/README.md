# benchmark_browser

A local web tool for reading the results of `stratalign benchmark`: every benchmark in
`outputs/benchmarks/`, newest first, each with its query latency by corpus size against the
P4-b target (< 1 s), where each query's time goes, how much the lower bound prunes, every
size in a table, and the benchmark's record and hardware. Any two benchmarks can be
overlaid, for example `ball` against `multi_agent`, or a run before and after a change.

```bash
uv run python -m benchmark_browser                  # http://127.0.0.1:8767/
uv run python -m benchmark_browser --open           # and open it in a browser
uv run python -m benchmark_browser --results outputs/benchmark   # the first, older benchmarks
uv run python -m benchmark_browser --results other/benchmarks --port 9000
```

Run it from the repository root, so the default `outputs/benchmarks` is found. Like the
corpus and evaluation browsers, it needs no dependencies beyond the project's own: a
standard-library HTTP server and a plain HTML/JavaScript page, with no build step. Its
default port (8767) is one above the evaluation browser's, so all three can run at once.

## Benchmarks

A **benchmark** is one timestamped folder `stratalign benchmark` wrote (D17), such as
`outputs/benchmarks/2026-11-28_10-15-02_m4/`: any folder directly inside `--results` that
has a `benchmark.json` or a `results.csv`. They are listed newest first, by the
`started_at` in `benchmark.json`; a benchmark without one (the older layout,
`outputs/benchmark/<method>/`) is dated by when its `results.csv` was written and marked
*No record*. The sidebar shows each one's `--name` (or folder name), when it ran, its
method and its median latency at the largest size, with a pill when it is still running,
failed, was interrupted, ran with uncommitted changes, or had a verified query that did
not match exhaustive search.

`--results` may instead point at a single benchmark's folder. Files are read on every
request, so a new benchmark shows up when the page is reloaded; one that is still running
is listed before it has results.

## The page

- **Benchmarks** on the left, newest first.
- **Header**: the benchmark and its method, and the latency chart's scale (log or linear).
  A benchmark that timed several query lengths (`stratalign benchmark --prefix-seconds`,
  D35) also has a picker of lengths (1 s ... 5 s): the whole page then shows that length's
  rows, and an overlaid benchmark its rows of the same length (older benchmarks' queries
  are all 5 s). A growing benchmark (`--growing`, D37) is marked "growing" in the list; its
  rows time the updates that reach each length, the first length's being the search's
  start, so overlaying it on a benchmark of fresh searches compares the two.
- **Tiles**, at the largest size: the median query (green under the 1 s target, red over)
  with its p95 and max; the share pruned and how many candidates were scored exactly; how
  many verified queries matched exhaustive search, over every size; the index's memory and
  build time.
- **Query latency by corpus size**: median, p95 and max on log-log axes, with the 1 s
  target dashed. Hover for every value at a size; click a series in the legend to hide it,
  hover it to highlight it. **Overlay** draws another benchmark dashed, with hollow points.
- **Where the time goes**: the median query split into bounding every candidate and
  refining (exact DTW on the survivors), one bar per size.
- **Pruning**: candidates scored exactly per query against the corpus size (what brute
  force would score), log-log; the overlay is drawn here too.
- **Every size**: the whole `results.csv` as a table; latencies at or over 1 s are red.
- **Benchmark details** on the right: the record from `benchmark.json` (name, folder,
  status, start and end time, duration, git commit and branch, uncommitted changes,
  package versions, any error, the command), the hardware, the settings, the corpus and
  the folder.
- **Keys**: `G` log or linear scale, `J`/`K` next or previous benchmark, `O` overlay on or
  off, `R`/`D` hide or show the benchmark list and the details (also the buttons at either
  end of the header; remembered in this browser).
- The address bar keeps the benchmark and the view
  (`#/2026-11-28_10-15-02_m4?scale=log&len=25&vs=...`; `len` is the query length in frames).

Corpora larger than the real one are grown with augmented situations, which are close to
their sources, so pruning there is probably easier than on real data of the same size
(D15). The page is about speed only, never quality.

## Code

- `benchmarks.py`: what is served. `Benchmarks` finds the benchmark folders and reads one
  benchmark's `results.csv` (numbers and `True`/`False` parsed, NaN as `null`, rows sorted
  by size, then query length), `run.json` and `benchmark.json` into plain data.
- `server.py`: the HTTP routes (listed at the top of the file). A request can only reach a
  benchmark that `Benchmarks.benchmarks` found, and only files directly in `static/`.
- `__main__.py`: the command line.
- `static/`: the page (`index.html`, `style.css`, `app.js`). The styling is the evaluation
  browser's (which follows the live browser's), so the tools look alike; the
  benchmark-only parts are at the end of `style.css`.

Tests are in `tests/benchmark_browser/`.

## Checks

As for the other tools: `tools/` is linted and formatted by ruff, and its tests run with
the suite, but it is **not** yet covered by mypy or the import contracts (D13). It passes
`uv run mypy tools/benchmark_browser` when run by hand.
