# cli

The `stratalign` command: the project's entry points, one subcommand each.

```bash
uv run stratalign prepare     # raw datasets -> prepared corpus (outputs/corpus/)
uv run stratalign evaluate    # prepared corpus -> scores (outputs/evaluations/<time>/)
uv run stratalign benchmark   # exact k-NN speed at 10^4-10^6 situations (outputs/benchmarks/<time>/)
uv run stratalign search --match Sample_Game_1 --at 12:34   # one moment's precedents (P4-c)
uv run stratalign figure --match Sample_Game_1 --at 12:34   # the same, drawn (outputs/figures/)
uv run stratalign spec interaction > mine.json              # a distance as a config, to edit
uv run stratalign evaluate --distance-specs mine.json --methods interaction   # and compare
uv run stratalign --help
```

This package only handles the command line. A subcommand defines its arguments,
calls library code in the other packages, and prints the result. Pipeline logic
belongs in those packages, not here, so it can be tested and reused without the CLI.
`cli` is a driving adapter (D44): it opens the driven ones (the raw datasets, the prepared corpus,
the run records), passes them to the core, and passes on what comes back.

- `main.py`: `main()`, the `stratalign` command (registered under `[project.scripts]`
  in `pyproject.toml`), and `build_parser()`, which adds every subcommand.
- `prepare.py`: `stratalign prepare`. Options: `--datasets` (default: all four),
  `--raw-dir` (default `data/raw`), `--out` (default `outputs/corpus`) and
  `--overwrite`. Calls `corpus_preparation.prepare_corpus`. `--synthetic` prepares
  synthetic play instead (Google Research Football, `grf`), by default into
  `outputs/synthetic`, never the corpus folder (D15, D34); a corpus dataset with
  `--synthetic`, or `grf` without it, is refused.
- `spec.py`: `stratalign spec NAME`. Prints a named method's distance as a JSON config
  (`distance_similarity_functions.spec_to_mapping`), the form `evaluate --distance-specs` reads
  (D53, `docs/methods/distance_specs.md`).
- `evaluate.py`: `stratalign evaluate`. Calls `situation_corpus.load_corpus`, then
  `evaluation.evaluate` and `run_records.write_result` for each run `runs_required` gives
  (with SoccerTrack included, a second run without it goes to the evaluation folder's
  `without_soccertrack/`, per D8). Each evaluation is written to a new timestamped
  folder under `--runs-dir`, with an `evaluation.json` (`run_records`). Options:

  | Group | Options (defaults) |
  |---|---|
  | data | `--corpus` (`outputs/corpus`), `--datasets` (all but SoccerTrack, D57), `--matches` (`all`, or only the `development` or `test` matches of D39), `--config` (a TOML file) |
  | output | `--runs-dir` (`outputs/evaluations`; a new `YYYY-MM-DD_HH-MM-SS` folder in it each time), `--name` (a label added to the folder name), `--output-dir` (write into exactly this folder instead) |
  | methods and targets | `--methods` (all eight, or none with `--distance-specs`), `--distance-specs` (JSON files, each a distance compared under its own name, D53), `--classifiers` (`gradient_boosting`; give none to skip), `--targets` (all three), `--last-seconds` (`METHOD=SECONDS ...`, how much of each situation's end a method compares; by default 0.2 s for `end_state` and the whole situation for the others, D41), `--band-seconds` (`METHOD=SECONDS ...`, a DTW distance's band; 0 compares frame t with frame t only, without DTW; by default 0.4 s, D48) |
  | protocol (D6) | `--situation-seconds` (5; how much of each possession's start is compared, at least 1, D40), `--k` (20), `--k-grid` (5 10 20 40), `--prior-strength` (1.0), `--max-neighbours` (60), `--bootstrap-resamples` (2000), `--seed` (0) |
  | speed | `--workers` (CPU count minus 2), `--retriever` (`brute`, or `cascade`: lower-bound pruning for every method but `end_state` and `play2vec`); results are identical for any value |

  A `--config` file is TOML whose keys are the option names, for example
  `methods = ["ball", "interaction"]`. Options on the command line override it, and
  the settings actually used are saved in `run.json` with the results.

- `benchmark.py`: `stratalign benchmark`. Loads the prepared corpus, then calls
  `evaluation.run_benchmark` and `run_records.write_benchmark`.
  Options: `--method` (`multi_agent`, `ball`, `interaction` or `end_state`), `--sizes` (10000 100000 1000000),
  `--queries` (50), `--k` (20), `--verify` (3 queries per size checked against an
  exhaustive search), `--seed`, `--corpus`, `--datasets`. Like `evaluate` (D16, D17),
  each benchmark gets a new timestamped folder under `--runs-dir` (`outputs/benchmarks`),
  named `<YYYY-MM-DD_HH-MM-SS>[_<name>]` (`--name`), holding `results.csv`, `run.json`
  and `benchmark.json` (the `evaluation.json` record: status, times, command, git
  commit, versions, settings, plus the method, hardware and a per-size summary).
  `--output-dir` writes into one exact folder instead. Corpora larger than the real one
  are grown with augmented situations, for speed only (D15). `--prefix-seconds 1 2 3 4 5`
  searches the queries cut to each length, as the live search does, with one row of
  results per size and length; `--queries-from outputs/synthetic` draws the queries from
  that folder's prepared matches (Google Research Football games), which are only ever
  queries, never indexed (D35). `--growing` (with `--prefix-seconds`) follows each query a
  frame at a time instead, updating a `GrowingSearch`, and also writes every update to
  `updates.csv` (D37). `--index flat|clustered|signatures` picks the index (the answers are
  the same): the flat one, the tree of boxes, or the tree ordered by prefix signatures
  (D38).

- `feature_ablation.py`: `stratalign feature-ablation develop|freeze|benchmark|figures`, experiment
  E4 (D59, `experiments/e4/e4-no-a-correction/PROTOCOL.md`). `develop` scores every E4a and E4b
  trial and runs forward selection for each `--configurations` on the development matches, through a
  cache of each config's per-situation scores (`--cache-dir`), so a stopped run resumes; `freeze`
  writes `frozen.json` from the three selections; `benchmark` scores it on the test matches;
  `figures` draws the charts. Results go to `--results-dir` (default
  `experiments/e4/e4-no-a-correction/results`). `--configurations instantaneous_state` develops the
  corrected A (D60), and `--plan a_correction` freezes, benchmarks and draws it beside E4's own B
  and C, read from `--e4-results-dir`.
- `run_folders.py`: `output_folder` (the `--output-dir`, or a new timestamped folder under
  `--runs-dir`) and `command_line` (the command as typed), shared by `evaluate` and `benchmark`.

To add a subcommand, write a module with `add_parser(commands)` that registers its
arguments and sets `run`, and add it to `build_parser()` in `main.py`.
- `search.py`: `stratalign search`. The precedents and forecasts of one moment of a match:
  the possession in progress at `--at MM:SS` of `--period`, up to that moment (at most its
  first 5 s), searched under each distance with `precedent_search`, the same
  interface as the live browser. Options: `--match` (and `--dataset` if the ID is
  ambiguous), `--period` (1), `--at`, `--possessions` (list the period's possessions
  instead), `--methods` (all four), `--k` (20), `--include-own-match`, `--json` (the live
  browser's answer, as JSON), `--corpus`, `--datasets` (every prepared one). Indexing takes
  about 18 s; the search itself a few milliseconds.
- `moments.py`: what `search` and `figure` share. `add_moment_arguments` registers the
  options that pick the moment and the corpus, `clock_row` and `clock` convert between
  `MM:SS` and a row of the period, and `find_match` finds the prepared match (exiting
  with a message when the ID is missing or needs `--dataset`). `load_moment_match` finds
  and loads the match the options name (exiting if it has no such period), and
  `describe_moment` is the moment as both commands print it.
- `figure.py`: `stratalign figure`. The same query and search as `search`, saved as a PNG
  (`visualization.comparison_figure`): the query once, then one row per distance with
  its three nearest precedents. Each panel is cut from its prepared match with
  `LiveMatch.window`, so it shows what happened next in the possession as well. Takes
  the same moment and corpus options (`moments.py`), plus `--out` (default
  `outputs/figures/<match>_P<period>_<MM>m<SS.s>s.png`). This replaced the scripts
  `demo_retrieval.py`, `compare_retrieval.py` and `demo_retrievals/` (D21).
