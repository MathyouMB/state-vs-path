# Code simplification

How to simplify code in this repository without changing what it does. Use it for any cleanup or
refactor pass, whether you are an agent or a person, and when reviewing one.

Adapted from the `code-simplification` skill in
[addyosmani/agent-skills](https://github.com/addyosmani/agent-skills/blob/e997ac5b9a74eab332d5e9793bb38a38c8cfdd74/skills/code-simplification/SKILL.md)
(MIT). This version is cut down to Python and to this project's rules. Where it differs from the
original, [`AGENTS.md`](../AGENTS.md) and [`decisions.md`](decisions.md) win.

## The goal

The goal is code that a new reader understands faster. Fewer lines is not the goal. Every change
must pass this test: would someone reading the paper's code follow the new version more easily
than the old one? This is D18 applied to existing code.

## Rules

1. **Behaviour stays exactly the same.** That means the same outputs for every input, the same
   errors and messages, the same side effects and ordering, and the same files written. In
   `distance_similarity_functions` and in the retrieval kernels, floating-point order of
   operations also counts as behaviour, and so does speed. If you are not sure a change keeps
   behaviour, don't make it.
2. **Tests are not edited to make a refactor pass.** If a test fails, the refactor changed
   behaviour, so revert it. Adding a test for a helper you made public is fine.
3. **Understand the code before you change it (Chesterton's fence).** Read the package README,
   the matching `docs/methods/` page and `git log -p` for the lines in question. Code that looks
   odd is often a recorded dataset quirk (see the list below).
4. **Follow the conventions in AGENTS.md** and don't impose outside preferences: imports only go
   downward, sibling imports are relative, method terms are used as names, constants are named,
   `Literal`/`Enum` types are used for closed sets, and docstrings are short.
5. **Keep a refactor apart from other changes.** It goes in its own PR, never mixed with a
   feature or a bug fix. Each commit has one theme, and each PR can be reviewed in one sitting.
6. **Stay in scope.** Don't rename or change the signature of a public name that another package
   imports unless that is the purpose of the PR. Check with
   `grep -rn <name> src tests tools` first.

## What to look for

| Signal | Usual fix |
|---|---|
| The same few lines in several modules | One public helper in the lowest package that needs it |
| Single-letter or abbreviated names (`r`, `qf`, `seq`) | The method's own term (`result`, `query_features`) |
| Bare numbers (`2000`, `9.15`, `1.5`) | A named constant, derived from its meaning where possible |
| A `str` field that only takes a few values | A `Literal` or `Enum` |
| Nested conditional expressions, deep nesting | `if`/`else`, guard clauses |
| Dead code, unused constants | Delete them, after grepping `src`, `tests` and `tools` |
| A private copy of a public function | Call the public one |
| A hand-written counting or building loop | `Counter`, or a comprehension, when the result is clearer |
| A comment that repeats the code, or a `# --- section ---` banner | Delete it |
| Rationale inside a docstring | Move it to `docs/methods/<method>.md` |

## What not to do

- Don't inline a helper whose name explains a concept.
- Don't merge two clear functions into one that takes flags.
- Don't add an abstraction (a callback helper, a base class) to remove a handful of similar
  lines. Duplication is cheaper than the wrong abstraction.
- Don't rework code that is already clean just to leave a mark on it.
- Don't share code between `data_inspection` and the rest of `src/`. It is standard-library only
  on purpose, so its duplication stays.

## Fences: odd-looking code that is deliberate

Read the decision before you touch any of these:

- The y-axis flips in the Metrica (kloppy `1 - y`) and SoccerTrack v2 loaders (D2, D3).
- The SoccerTrack v2 byte-level GSR scan (D3).
- PFF's raw ball with smoothed players (D7).
- The resampling arithmetic in the loaders (D5).
- The Numba kernels in `banded_dtw`, `lower_bounds`, `weighted_mean_bounds` and `feature_index`.
- The order of random draws in the play2vec training code.

## How to check that behaviour is unchanged

`scripts/check.sh` must pass, but on its own it is not enough evidence for a refactor:

- **Numerics:** before editing, save the outputs of the functions you touch on a fixed random
  input. After each commit, check that they are byte-for-byte equal (`np.array_equal`; a
  tolerance is not enough).
- **Figures:** render the old and the new figure to RGBA and compare the pixels.
- **CLI output:** diff the printed text and the written JSON before and after.
- **Loaders:** the real-data tests skip when `data/raw/` is missing, which is the case in a
  worktree. Run `uv run pytest tests/dataset_loaders` from the main checkout before merging a
  loader refactor.

## The PR description

Explain why each change keeps behaviour the same. List what you considered and left alone, with
a reason, and list anything outside the PR's scope that you would suggest for later.
