# cli

The `stratalign` command: the project's entry points, one subcommand each.

```bash
uv run stratalign prepare     # raw datasets -> prepared corpus (outputs/corpus/)
uv run stratalign --help
```

This package only handles the command line. A subcommand defines its arguments,
calls library code in the other packages, and prints the result. Pipeline logic
belongs in those packages, not here, so it can be tested and reused without the CLI.
`cli` is the top layer: it may import any package, and none may import it.

- `main.py`: `main()`, the `stratalign` command (registered under `[project.scripts]`
  in `pyproject.toml`), and `build_parser()`, which adds every subcommand.
- `prepare.py`: `stratalign prepare`. Options: `--datasets` (default: all four),
  `--raw-dir` (default `data/raw`), `--out` (default `outputs/corpus`) and
  `--overwrite`. Calls `dataset_loaders.prepared.prepare_corpus`.

To add a subcommand, write a module with `add_parser(commands)` that registers its
arguments and sets `run`, and add it to `build_parser()` in `main.py`.
