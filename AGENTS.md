# Rules for coding agents

These rules apply to every AI agent working in this repository (Claude Code, Codex, Cursor, …).
Several are enforced mechanically; the rest are expected.

## Project decisions

Read [`docs/decisions.md`](docs/decisions.md) before you work on the corpus, the experiments or
the paper. It records what has been agreed (for example, which datasets are in the corpus) and
the questions that are still open. Follow it, do not act on an open question without asking,
and add a new decision there once the user settles it.

## The quality gate

```bash
scripts/check.sh          # ruff format, ruff lint, mypy, import contracts, pytest
scripts/check.sh --fast   # same, without the test suite
```

Work is not finished until `scripts/check.sh` passes. The same script runs in the git
pre-commit hook and in CI (`.github/workflows/check.yml`).

## Never

- **Weaken a check to make code pass.** No new `# noqa`, `# type: ignore`, `# pragma: no cover`,
  `# fmt: off`, `pytest.mark.skip`/`xfail`, and no edits to the `[tool.ruff]`, `[tool.mypy]`,
  `[tool.importlinter]` or `[tool.pytest]` sections of `pyproject.toml`. If you think a rule is
  wrong, stop and ask the user.
- **Delete or rewrite a test so it passes.** If a test fails, fix the code, or explain to the user
  why the test is wrong.
- **Touch `data/raw/`.** It is ~71 GB of source data and read-only. Write outputs to `outputs/`.
- **Edit `uv.lock` by hand or use `pip install`.** Use `uv add <pkg>` / `uv add --dev <pkg>`.
- **Run destructive git:** `push --force`, `reset --hard`, `clean -f`, `checkout -- .`,
  `branch -D`, `stash drop`, history rewrites, or `--no-verify`. Do not push to `master`;
  use a branch and a PR.
- **Edit the guardrails:** `.claude/`, `.githooks/`, `.github/workflows/`, `scripts/check.sh`.
- Run `rm -r`/`rm -rf`, `find -delete`, `sudo`, or upload to Hugging Face.

## Architecture

Packages live in `src/` and may only import downward (enforced by import-linter):

```
cli                            <- the `stratalign` command: arguments and output only
precedent_search               <- the live search (P4-c) over the evaluation corpus
evaluation
visualization | pitch_orientation | nearest_neighbor_retrieval_algorithms
segmentation  | distance_similarity_functions
dataset_loaders
prepared_corpus                <- the only code that writes or reads the prepared matches
soccer_situation_domain        <- depends on nothing in the project
```

If a change seems to need an upward import, move the shared piece down a layer instead.

[`src/README.md`](src/README.md) draws this as Mermaid diagrams: the package dependencies,
and a sequence diagram for each entry point (`stratalign prepare`, loading the prepared
corpus, the CLI subcommands, the live browser). **Keep them current:** when you add, move,
rename or remove a package or module, change what imports what between packages, or change
what an entry point calls, update the diagrams in the same PR.

## Readable code

The code is a research artifact: a reader should be able to follow it without comments
(see `docs/decisions.md`, D18).

For a cleanup or refactor pass, follow [`docs/code-simplification.md`](docs/code-simplification.md):
behaviour stays byte-identical, one theme per commit, refactors are kept apart from features.

- Name things after the method's own terms: `carrier`, `opponent_distances`, `lagged_frame`, not
  `c`, `opp`, `s`. Short names are fine only for loop indices over a few lines and maths symbols
  the docs define.
- No magic numbers or indices. Name a column (`values[:, PRESSURE]`), and derive a constant from
  its meaning (`round(0.2 / FRAME_SECONDS)`, not `5  # 0.2 s at 25 Hz`).
- Use types for closed sets of values (`Literal`, `Enum`), not `str` plus a comment.
- A docstring says what a thing is or returns, in a sentence or two. Why it was designed that way
  (scales, thresholds, earlier versions, diagnostic numbers) goes in `docs/methods/<method>.md`.
- A helper used by another module is public; never import a `_private` name across modules.
- Comments are for what the code cannot say: a source's quirk, a reference, a non-obvious why.

## Code standards

- Python 3.13+. Fully type-annotate everything in `src/` (mypy enforces it).
- Keep changes small and focused; do not reformat or refactor code unrelated to the task.
- New behaviour comes with tests under `tests/<package>/`, mirroring `src/`.
- Write tests to be read. Each test has three sections, setup, the call under test and the
  checks, separated by a blank line and never marked with `# Arrange`/`# Act`/`# Assert`
  comments. Make the call before the checks rather than inside an `assert`. A
  `with pytest.raises(...)` block is both the call and the check.
- Each package has a `README.md`; update it when you change what the package does.
- Import another package's names from its root: `from evaluation import load_corpus`, never
  `from evaluation.corpus import load_corpus` (D43; import-linter enforces it). Each package's
  `__init__.py` exports what other packages use; when you need another name, add it there. A
  package's own tests import the names it does not export from their file.
- Inside a package, prefer sibling-relative imports (`from .base import X`); never `from ..`, and
  never from the package's own root, which would be a cycle.
