<p align="center">
  <img src="assets/logo.svg" alt="State vs. Path logo" width="128">
</p>

<h1 align="center">State vs. Path</h1>

<p align="center"><b>Multi-agent precedent retrieval over soccer tracking data</b></p>

Coaches reason by precedent: *we have been in a situation like this before, so what
happened next?* State vs. Path finds the past situations most similar to a given one,
using the tracking of all 22 players and the ball, and turns what happened after them
into a forecast of what happens next.

## The name

State vs. Path is a course project, named after its paper, *State vs. Path: Evaluating
Outcome-Predictive Validity in Multi-Agent Tactical Precedent Retrieval*. It works on
Project 4 of the CARDS lab's research program, *From Pixels to Decisions*
(`sources/cards_soccer_analytics_research_program.pdf`). The program calls that project
StratAlign 2.0, and that name is kept for the lab's final, publishable work, not for this
repository (D62). It builds on the lab's original
[StratAlign](sources/stratalign_paper.pdf), which retrieves similar possessions by
the ball's trajectory alone.

To keep them apart:

- **State vs. Path** is this project: the system as a whole.
- **StratAlign 1.0** is the original, ball-only method. Here it is a baseline the
  other methods are compared against, called `ball` in the code.

The repository and the `pyproject.toml` project are `state-vs-path`, and the command is
`svp`. The Hugging Face dataset is still `p4a-raw`, after the first part of Project 4,
which covers more than that first part:

| Part | What it covers | Status |
|---|---|---|
| **P4&#8209;a** | A unified corpus, the multi-agent distance, and the predictive-validity pilot: do retrieved precedents forecast what happens next better than base rates and ball-only retrieval? | In progress |
| **P4&#8209;b** | Indexing, lower bounds and scale: fast nearest-neighbour search over many more situations | Planned |
| **P4&#8209;c** | Live retrieval as a match is being played | Not started |

For P4-a, our proposal (`sources/project_proposal.pdf`) asks whether player
interactions improve retrieval. It compares four methods: ball-only (StratAlign 1.0),
multi-agent (team shape), interaction-aware (defensive pressure, teammate support and
closing speed) and a play2vec-style learned embedding. The corpus is Metrica, IDSSE,
PFF World Cup 2022 and SoccerTrack; SoccerTrack is prepared and searchable but left out
of the evaluation for the checkpoint paper (D57). Project decisions are recorded in
[`docs/decisions.md`](docs/decisions.md).

## Using it

Everything runs through one command, `svp`, from the repository root:

```bash
uv run svp prepare                            # raw data -> outputs/corpus/
uv run svp evaluate --datasets metrica        # a quick evaluation (~30 s)
uv run svp evaluate                           # the full evaluation
uv run svp evaluate --situation-seconds 3     # the same, on 3 s situations, not 5 s
uv run svp benchmark                          # k-NN speed at 10^4-10^6 situations
uv run svp benchmark --index clustered        # the same, with the opt-in clustered index
uv run svp search --match Sample_Game_1 --at 12:34   # one moment's precedents
uv run svp figure --match Sample_Game_1 --at 12:34   # the same, drawn as a PNG
uv run svp --help                             # every command and option
```

1. **`prepare`** loads each match through its dataset's loader, already normalised
   (metres from the centre spot, 25 Hz), and saves it as
   `outputs/corpus/<dataset>/<match>/` with a `match.json` and a `tracking.npz`. This is
   the prepared corpus ([`src/adapters/driven/prepared_corpus`](src/adapters/driven/prepared_corpus/README.md)).
   Matches already prepared are skipped. Run it once.
2. **`evaluate`** reads the prepared corpus. Every situation's k nearest situations
   from *other* matches forecast what happens next, with each retrieval method, and
   the forecasts are scored against what happened (Brier score and log-loss, against
   the base rate and ball-only retrieval). Each evaluation goes into a new timestamped
   folder, `outputs/evaluations/2026-11-28_10-15-02/` (`--name` adds a label), so
   earlier results are kept. SoccerTrack is left out unless `--datasets` names it (D57);
   with it, the run is repeated without it,
   into that folder's `without_soccertrack/` (D8). An `evaluation.json` in the folder
   records the status, times, command, git commit, package versions and settings.
3. **`benchmark`** times exact nearest-neighbour search (P4-b) on corpora of 10^4,
   10^5 and 10^6 situations, grown from the real one with augmented situations for
   speed only (D15). Each benchmark goes into a new timestamped folder in
   `outputs/benchmarks/`, like an evaluation. By default it times the flat
   `FeatureIndex`. `--index clustered` times `ClusteredFeatureIndex` instead, which
   groups similar situations into boxes so whole boxes can be skipped. The results are
   identical. It is faster only on large corpora (multi_agent, 12 threads: 1.8× at
   10^5, 5.3× at 10^6, about 10% slower at 10^4) and needs about twice the memory.
   It is opt-in: nothing else uses it. `search`, `figure` and the live browser use the
   flat index, and `evaluate` ranks by brute force (`docs/methods/clustered_index.md`).
4. **`search`** takes the possession in progress at one moment of a match (`--match`,
   `--period`, `--at MM:SS`) and prints its precedents and outcome forecasts under each
   distance: the same search as the live browser (P4-c, D19). `--possessions` lists a
   period's possessions to pick a moment from, and `--json` prints the answer as JSON.
5. **`figure`** runs the same search and saves it as a pitch figure in
   `outputs/figures/`: the query, then each distance's three nearest precedents (D21).

For `evaluate`, `--datasets`, `--methods`, `--targets`, `--situation-seconds`, `--k` and the other
options choose what to run. `--config run.toml` reads them from a file. See `uv run svp <command> --help`
and [`src/adapters/driving/cli/README.md`](src/adapters/driving/cli/README.md).

## Tools

Three local web pages for working with the data, beside the command line in
`src/adapters/driving/`.

- [`src/adapters/driving/live_browser`](src/adapters/driving/live_browser/README.md): a local web page for browsing the
  prepared corpus, and the P4-c demo. Play a match back on a pitch with its possessions
  and events, as if it were live, while the possession in progress is searched for
  precedents under every distance as it unfolds, with their outcome forecasts side by side;
  pause anywhere, pick any possession or event, preview a precedent and jump to it. The same
  search is on the command line as `svp search` (D19), and `svp figure` saves
  a moment and its precedents as a pitch figure (D21).

  ```bash
  uv run python -m live_browser --open   # serves outputs/corpus/ at http://127.0.0.1:8768/
  ```

- [`src/adapters/driving/evaluation_browser`](src/adapters/driving/evaluation_browser/README.md): a local web page for
  reading the results of `svp evaluate`: every evaluation in `outputs/evaluations/`,
  newest first, with scores by k, the planned comparisons with their intervals,
  calibration and each run's settings; any two runs can be overlaid.

  ```bash
  uv run python -m evaluation_browser --open   # serves outputs/evaluations/ at http://127.0.0.1:8766/
  ```

- [`src/adapters/driving/benchmark_browser`](src/adapters/driving/benchmark_browser/README.md): a local web page for
  reading the results of `svp benchmark`: every benchmark in `outputs/benchmarks/`,
  newest first, with query latency by corpus size against the 1 s target, where the time
  goes, pruning, every size in a table, and each benchmark's record and hardware; any two
  benchmarks can be overlaid.

  ```bash
  uv run python -m benchmark_browser --open    # serves outputs/benchmarks/ at http://127.0.0.1:8767/
  ```

## Development

```bash
uv sync                               # install dependencies, including dev tools
git config core.hooksPath .githooks   # run the quality gate before every commit
scripts/check.sh                      # ruff, mypy, import contracts, tests
```

The code is a hexagon (ports and adapters): `src/core/` is the football, the methods, the
experiments and the live search, and `src/adapters/` connects it to files, plots, the command line
and the web pages. `tests/` has the same folders. [`src/README.md`](src/README.md) shows how the
packages fit together and what each command calls.

Rules for AI coding agents, and the guardrails that enforce them, are in
[AGENTS.md](AGENTS.md).

## Getting the data

The raw datasets are not in Git (`data/raw/` is ignored). They are stored in a
private Hugging Face dataset,
[`MathyouMB/p4a-raw`](https://huggingface.co/datasets/MathyouMB/p4a-raw)
(~73 GB). You need a Hugging Face account that has been given access to it.

```bash
pip install -U huggingface_hub   # provides the `hf` CLI
hf auth login                    # paste a token from https://huggingface.co/settings/tokens
hf download MathyouMB/p4a-raw --repo-type dataset --local-dir data/raw
```

Run the download from the repository root. It resumes if interrupted, so just
re-run the same command. The result is one folder per dataset:

| Folder | Size |
|---|---|
| `soccertrack` | 62 GB |
| `pff-world-cup-2022` | 5.7 GB |
| `idsse` | 2.6 GB |
| `skillcorner` | 1.9 GB |
| `metrica` | 180 MB |

To fetch only some datasets, add one `--include` per folder, e.g.
`--include "metrica/*" --include "skillcorner/*"`.

Each dataset keeps its original license (see the `LICENSE`/`README` files in
its folder). Do not make the Hugging Face copy public without checking them.
