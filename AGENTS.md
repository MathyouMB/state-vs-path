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

The code is a hexagon (ports and adapters, D44). `src/core` is the football, the methods, the
experiments and the live search. `src/adapters` connects it to everything else: files, kloppy,
matplotlib, the command line, web pages. Imports point inward, and import-linter enforces it. A
package may import only from the lines below its own:

```
src/adapters/driving    cli | live_browser | evaluation_browser | benchmark_browser
src/adapters/driven     dataset_loaders | prepared_corpus | run_records | visualization
src/core/application    corpus_preparation | evaluation | precedent_search
                        situation_corpus                  <- what the last two start from
src/core/ports          match_ports                       <- what the core asks of the outside
src/core/domain         nearest_neighbor_retrieval_algorithms
                        segmentation | pitch_orientation | distance_similarity_functions
                        soccer_situation_domain           <- depends on nothing in the project
```

- **The core touches no files, processes or plots:** no `pathlib`, `json`, `subprocess`,
  `matplotlib` or kloppy in it. It is handed a `MatchStore` and returns its results.
- **The core needs something from the outside:** describe it as a protocol in `src/core/ports` and
  implement it in a driven adapter. The caller (`cli`, the live browser, a test) passes it in. If the
  core only has something to give, return it.
- **Adapters on the same side never import each other.** A driving adapter opens the driven ones
  and connects them to the core.
- **An import points outward:** move the shared piece inward instead.
- **The folders are not packages.** Write `from evaluation import evaluate`, never a path through
  `core` or `adapters`. A package goes in one of the five folders, never directly in `core/` or
  `adapters/` (D44).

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
- Write code in paragraphs (D45). Put a blank line where you would pause if you explained the code
  aloud: between the checks, the setup, the main work and the result, and after an indented block.
  Keep a value next to the lines that use it, and a loop next to the lines that set it up. A short
  function that is one thought needs no blank lines. `tests/test_code_paragraphs.py` finds code in
  `src/` that runs on, but it cannot tell where a thought ends, so do not stop at making it pass.

## Code standards

- Python 3.13+. Fully type-annotate everything in `src/` (mypy enforces it).
- Keep changes small and focused; do not reformat or refactor code unrelated to the task.
- New behaviour comes with tests. `tests/` has the same folders as `src/`, so the tests of
  `src/core/domain/segmentation` are in `tests/core/domain/segmentation`.
- Write tests to be read. Each test has three sections, setup, the call under test and the
  checks, separated by a blank line and never marked with `# Arrange`/`# Act`/`# Assert`
  comments. Make the call before the checks rather than inside an `assert`. A
  `with pytest.raises(...)` block is both the call and the check.
- Each package has a `README.md`; update it when you change what the package does.
- Import another package's names from its root: `from situation_corpus import load_corpus`, never
  `from situation_corpus.corpus import load_corpus` (D43; import-linter enforces it). Each package's
  `__init__.py` exports what other packages use; when you need another name, add it there. A
  package's own tests import the names it does not export from their file.
- Inside a package, prefer sibling-relative imports (`from .base import X`); never `from ..`, and
  never from the package's own root, which would be a cycle.
