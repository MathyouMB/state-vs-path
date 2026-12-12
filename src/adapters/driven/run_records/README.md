# run_records

What a run leaves on disk, so that it can be kept, compared and traced back to the code that made
it (D16, D17). `evaluation` computes the results and knows nothing about files. `cli` passes them
on to this package.

Each evaluation gets a new timestamped folder, `outputs/evaluations/<YYYY-MM-DD_HH-MM-SS>/`, and
each speed benchmark one in `outputs/benchmarks/`:

```
evaluation.json                         the record of the whole evaluation
scores.csv  comparisons.csv             the run on every chosen dataset
calibration.png  run.json
without_soccertrack/                    the D8 rerun, when SoccerTrack is included

benchmark.json                          the same record, for a benchmark
results.csv  run.json                   one row per corpus size and query length
updates.csv                             with --growing: one row per update

evaluation.json                         the record, for stratalign state-versus-path
grid.csv  tables.md  sanity.json        the grid's scores, its tables and the sanity check
```

- `folders.py`: the folder (`new_evaluation_dir`) and its record. The record is written when the
  run starts (status `running`) and again when it ends (`complete`, `failed` or `interrupted`).
  It holds the start and end time, the command, the git commit and whether tracked files had
  uncommitted changes, package versions (numba among them), the datasets, every setting and a
  summary of each run. The full field list is in the module docstring.
- `evaluation_files.py`: `write_result` writes an evaluation run's files, and `run_summary` is
  the run's entry in the record.
- `state_versus_path_files.py`: `write_state_versus_path` writes a state-versus-path run's files.
- `benchmark_files.py`: `write_benchmark` writes a benchmark's files, and `hardware_info` names
  the machine they were measured on.

`evaluation_browser` and `benchmark_browser` show these folders as web pages. They take the file
names and `read_record` from here, and two tests read back through them what was just written.
