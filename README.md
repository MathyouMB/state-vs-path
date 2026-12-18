<p align="center">
  <img src="assets/logo.svg" alt="State vs. Path logo" width="112">
</p>

<h1 align="center">State vs. Path</h1>

<p align="center">
  <b>Precedent retrieval over soccer tracking data: is a moment defined by where everyone is, or by how they got there?</b><br>
  A course project for COMP 5118, Trends in Big Data Management (Carleton University, Fall 2026)
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/state-vs-path-still.svg">
    <img src="assets/state-vs-path.svg" width="100%" alt="Two pitches, side by side, show the same five seconds of a possession. Then each is searched for the 20 most similar moments in 72 other matches: on the left by its path, the ball's whole five seconds aligned in time, and on the right by its state, everyone's positions and motion at the last instant. The path's precedents follow the same route but end all over the pitch, and 8 of their 20 balls go on to reach the final third. The state's precedents come from everywhere but end in the same place, and 18 of them reach it. Then the real continuation is shown: it reaches the final third.">
  </picture>
</p>

Coaches reason by precedent: *we have been in a situation like this before, so what happened
next?* This project searches 73 matches of tracking data (all 22 players and the ball, 25 times a
second) for the moments most like a given one, and turns what happened after them into a forecast.

The question in the name is what "most like" should mean:

- **The path:** two moments are alike if play got there the same way. The last few seconds are
  compared frame by frame, aligned with dynamic time warping (DTW). This is how trajectory search
  usually works, including the lab's original [StratAlign](sources/stratalign_paper.pdf).
- **The state:** two moments are alike if everyone is in the same place *now*: where the ball is,
  where both teams stand and how they are moving. How they got there does not count.

We judge them by which one's precedents **forecast what happens next** better, in matches the
search has never seen. **The state wins.** On the held-out test matches, the best state
representation scores a Brier skill of 0.142 and the best path representation 0.109. Every set of
player features we tried does better compared at one frame than along the trajectory
([`experiments/e4`](experiments/e4/README.md)). The animation above is one moment, picked to show
the difference; the numbers are over 7,415.

## About this project

This is a term project for [COMP 5118](sources/comp5118_course_page.html), taught by Dr. Ahmed
El-Roby. It is the course-sized first part (P4-a) of Project 4 in the CARDS lab's research program,
*From Pixels to Decisions* ([`sources/`](sources/README.md)). The program calls Project 4
StratAlign 2.0; that name is kept for the lab's later, publishable work, and this repository is
named after its paper, *State vs. Path: Evaluating Outcome-Predictive Validity in Multi-Agent
Tactical Precedent Retrieval* (D62).

What it is, and is not:

- It is a working search engine (`svp`), the evaluation behind the paper, and the four experiments
  the paper reports, each reproducible from one folder.
- It measures how well precedents **forecast outcomes**, not whether a coach would call them
  tactically similar.
- The data is 73 matches: 2 from Metrica, 7 from IDSSE and 64 from the PFF FC World Cup 2022
  release. SoccerTrack is prepared and searchable but left out of the evaluation (D57), and
  SkillCorner is not used (D1).

Every choice of this kind is recorded, with who agreed it and why, in
[`docs/decisions.md`](docs/decisions.md). The D numbers in this README point there.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and access to the raw data (see [Getting the
data](#getting-the-data)).

```bash
uv sync                                    # install
uv run svp prepare                         # raw data -> outputs/corpus/  (once)
uv run svp search --match DFL-MAT-J03WOY --at 17:17   # one moment's precedents
```

`svp` is the whole project from the command line. `uv run svp --help` lists the commands, and
`uv run svp <command> --help` gives every option of one.

| Command | What it does | Writes to |
|---|---|---|
| [`prepare`](#svp-prepare) | Loads the raw datasets into one shared format | `outputs/corpus/` |
| [`search`](#svp-search) | Finds the precedents of one moment and prints their forecasts | the terminal |
| [`figure`](#svp-figure) | Draws the same search on a pitch | `outputs/figures/` |
| [`evaluate`](#svp-evaluate) | Scores how well each method's precedents forecast what happens next | `outputs/evaluations/` |
| [`spec`](#svp-spec-and-your-own-distances) | Prints a method as a JSON config you can edit and evaluate | the terminal |
| [`feature-ablation`](#svp-feature-ablation) | Runs experiment E4, which feature groups matter | `experiments/e4/` |
| [`benchmark`](#svp-benchmark) | Times nearest-neighbour search on corpora up to 10⁶ situations | `outputs/benchmarks/` |

## Using the CLI

### `svp prepare`

Reads each match through its dataset's loader, puts it in one coordinate system (metres from the
centre spot, 25 Hz) and saves it as `outputs/corpus/<dataset>/<match>/`, a `match.json` and a
`tracking.npz`. This is the *prepared corpus* every other command reads. Matches already prepared
are skipped, so run it once.

```bash
uv run svp prepare                                    # every corpus dataset
uv run svp prepare --datasets metrica                 # just Metrica (2 matches, a minute)
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus   # the paper's 73
```

### `svp search`

Takes the possession in progress at one moment of a match, and finds its 20 nearest situations in
*other* matches under each method. It prints them, and what happened after them as a forecast of
the next action, how the possession ends and whether the ball reaches the final third.

```bash
uv run svp search --match DFL-MAT-J03WOY --possessions            # list a period's possessions
uv run svp search --match DFL-MAT-J03WOY --at 17:17               # search one moment
uv run svp search --match DFL-MAT-J03WOY --at 17:17 --methods ball end_state --k 10
uv run svp search --match Sample_Game_1 --period 2 --at 6:19.1 --json
```

```text
$ uv run svp search --match DFL-MAT-J03WOY --at 17:17 --methods ball end_state --k 5

idsse/DFL-MAT-J03WOY · period 1 · 17:17.0
Away in possession since 17:12.1: searching with its first 5.0 s of 5 s

                                   ball  end_state    base
next_action     pass                46%        63%     77%
                shot                 0%        17%      3%
                loss                53%         3%     19%
                stoppage             0%        17%      2%
possession_end  shot                18%        35%     10%
                turnover            44%        44%     67%
                out_of_play         36%         3%     18%
                foul_won             1%        18%      5%
final_third     no                  58%        25%     49%
                yes                 42%        75%     51%

ball: 18 of 8982 candidates scored exactly, 51.6 ms
   1  idsse/DFL-MAT-J03WN1           P1 32:45.1  d=  5.430  pass / turnover / yes
   2  pff/3855                       P2 52:25.5  d=  6.024  loss / turnover / no
   ...

end_state: 10 of 8982 candidates scored exactly, 1.4 ms
   1  pff/10509                      P1 42:02.0  d=  3.745  shot / shot / yes
   2  pff/3855                       P2 31:47.7  d=  3.914  pass / turnover / yes
   ...

what happened (next action / possession end / final third): pass / out_of_play / yes
```

`--at` is the time into the period (`MM:SS`, `MM:SS.s` or seconds). `search` looks through every
prepared dataset unless `--datasets` says otherwise; the evaluation leaves SoccerTrack out. The four
methods are:

| Method | Compares | Path or state |
|---|---|---|
| `ball` | the ball's positions, along a DTW path (StratAlign 1.0, the baseline) | path |
| `multi_agent` | the ball and both teams' shape, along a DTW path | path |
| `interaction` | `multi_agent` plus pressure on the ball carrier, support and closing speed | path |
| `end_state` | 37 features of the last 0.2 s: ball, teams, lines, pressure, motion | state |

Each is described in [`docs/methods/`](docs/methods/README.md).

### `svp figure`

The same search, saved as a PNG: the query, then each method's three nearest precedents.

```bash
uv run svp figure --match DFL-MAT-J03WOY --at 17:17
uv run svp figure --match Sample_Game_1 --at 12:34 --methods ball end_state --out moment.png
```

### `svp evaluate`

The experiment behind every number in the paper. Each situation is the first 5 s of a possession.
For every situation, its k nearest situations from other matches (leave one match out) forecast
three outcomes, and the forecasts are scored against what happened by Brier score and log-loss,
against the base rate and against `ball`. Differences come with paired-bootstrap intervals.

```bash
uv run svp evaluate --datasets metrica                 # a quick run (~30 s)
uv run svp evaluate                                    # every method, 73 matches
uv run svp evaluate --methods ball end_state --matches test --name state-vs-path
```

The options worth knowing:

- **What to compare:** `--methods`, `--distance-specs FILE...` (your own configs), `--classifiers`
  (a gradient-boosting baseline; give none to skip), `--targets`.
- **Path or state:** `--last-seconds ball=0.04` compares only the last frame of `ball` instead of
  the whole 5 s; `--band-seconds ball=0` turns DTW off. `--situation-seconds 3` cuts shorter
  situations.
- **Which data:** `--datasets`, `--matches development|test` (the D39 split), `--corpus`.
- **The protocol:** `--k`, `--k-grid`, `--prior-strength`, `--bootstrap-resamples`, `--seed`. The
  defaults were fixed in advance (D6).
- **A config file:** `--config run.toml` reads any of these from a file.

Each run gets its own folder, `outputs/evaluations/<date>_<time>_<name>/`, so earlier results are
kept. It holds `evaluation.json` (the command, git commit, package versions and settings),
`scores.csv`, `comparisons.csv` and a calibration plot. Open them in the evaluation browser
(below).

### `svp spec` and your own distances

A method is a JSON config: feature groups, their weights and scales, and how time is compared.
`spec` prints a built-in one; edit it and pass it back to `evaluate`.

```bash
uv run svp spec ball > my_ball.json          # edit: features, weights, "time": {...}
uv run svp evaluate --methods ball --distance-specs my_ball.json --matches development
```

The configs used in the paper are in each experiment's `configs/` folder. The format is in
[`docs/methods/distance_specs.md`](docs/methods/distance_specs.md).

### `svp feature-ablation`

Experiment E4: which tactical feature groups help, under a state, a state with recent motion, and
the full path. It develops on the development matches, freezes its choices, and benchmarks once
on the test matches. Its pre-registered protocol and results are in
[`experiments/e4/`](experiments/e4/README.md).

```bash
uv run svp feature-ablation develop --configurations current_state history_state \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4
uv run svp feature-ablation develop --configurations trajectory \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4   # ~5 h, resumable
uv run svp feature-ablation freeze --results-dir outputs/experiments/e4
uv run svp feature-ablation benchmark \
  --corpus outputs/experiments/corpus --results-dir outputs/experiments/e4
uv run svp feature-ablation figures --results-dir outputs/experiments/e4
```

That is the first run. Its current state turned out to use motion, and was corrected with
`--plan a_correction` (D60); both runs and their exact commands are in `experiments/e4/`.

### `svp benchmark`

Times exact k-nearest-neighbour search on corpora grown to 10⁴, 10⁵ and 10⁶ situations with
augmented copies (for speed only, D15), and checks a few answers against exhaustive search.

```bash
uv run svp benchmark                                # multi_agent, flat index
uv run svp benchmark --method end_state --sizes 10000 100000
uv run svp benchmark --index clustered --threads 12 # skip boxes of similar situations
```

### The web pages

Three local pages sit beside the CLI. Each serves a folder of `outputs/` and opens a browser.

```bash
uv run python -m live_browser --open         # replay a match and search it as it plays
uv run python -m evaluation_browser --open   # read and overlay svp evaluate runs
uv run python -m benchmark_browser --open    # read and overlay svp benchmark runs
```

## Reproducing the paper

Each experiment is a folder with its question, configs, exact commands, logs and results (D58):

| Folder | Question | Answer, in short |
|---|---|---|
| [`experiments/e1`](experiments/e1/README.md) | Does team shape help over the ball alone? | Not when the whole path is compared. |
| [`experiments/e2`](experiments/e2/README.md) | How much of the 5 s should be compared? | Less is better: team shape helps only near the last frame, and is best there on all three outcomes. |
| [`experiments/e3`](experiments/e3/README.md) | Does DTW matter? | Barely: at most 0.003 Brier. |
| [`experiments/e4`](experiments/e4/README.md) | Which features, and as a state or a path? | The ball, the players around it and the teams' motion, compared at one frame. |

```bash
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus
OUT=outputs/experiments/e2 experiments/e2/run.sh       # for example, E2's seven runs (~15 min)
```

## What is where

| Folder | What it holds |
|---|---|
| [`src/core/domain/`](src/core/domain) | The football and the methods: possessions and situations, attacking direction, the distances (`ball`, `multi_agent`, `interaction`, `end_state`, play2vec) and nearest-neighbour search. Depends on nothing else in the project. |
| [`src/core/ports/`](src/core/ports) | What the core asks of the outside, such as a store of matches. |
| [`src/core/application/`](src/core/application) | What you can do with it: build the corpus, evaluate, search one moment. |
| [`src/adapters/driving/`](src/adapters/driving) | What calls the core: the `svp` command and the three web pages. |
| [`src/adapters/driven/`](src/adapters/driven) | What the core is connected to: the dataset loaders, the prepared corpus on disk, run records and plots. |
| [`tests/`](tests) | The tests, in the same folders as `src/`. |
| [`experiments/`](experiments) | E1 to E4, the paper's experiments, each reproducible from its folder. |
| [`docs/decisions.md`](docs/decisions.md) | Every project decision, numbered (D1, D2, ...), with who agreed it and why. |
| [`docs/methods/`](docs/methods/README.md) | How each method works and why it was designed that way. |
| [`sources/`](sources/README.md) | The course page, the proposal, the research program and the original StratAlign paper. |
| [`assets/`](assets) | The logo and this page's animation. |
| [`scripts/`](scripts) | The quality gate (`check.sh`) and the script that draws this page's animation. |
| `data/raw/` | The raw datasets, not in Git (see below). Read-only. |
| `outputs/` | Everything the CLI writes: the prepared corpus, evaluations, figures, benchmarks. Not in Git. |

The code is arranged as ports and adapters (D44): the core touches no files or plots, and imports
only point inward. [`src/README.md`](src/README.md) draws how the packages depend on each other
and what each command calls, and every package has a README of its own.

## Development

```bash
uv sync                               # dependencies, including the dev tools
git config core.hooksPath .githooks   # run the quality gate before every commit
scripts/check.sh                      # ruff, mypy, import contracts, tests
```

The animation at the top is drawn from the prepared corpus by
`uv run python scripts/readme_hero.py`. Rules for AI coding agents, and the guardrails that enforce
them, are in [AGENTS.md](AGENTS.md).

## Getting the data

The raw datasets are not in Git. They are in a private Hugging Face dataset,
[`MathyouMB/p4a-raw`](https://huggingface.co/datasets/MathyouMB/p4a-raw) (~73 GB), and you need an
account that has been given access to it.

```bash
uv tool install huggingface_hub   # provides the `hf` CLI
hf auth login                     # paste a token from https://huggingface.co/settings/tokens
hf download MathyouMB/p4a-raw --repo-type dataset --local-dir data/raw
```

Run it from the repository root; it resumes if interrupted. To fetch only some datasets, add
`--include "metrica/*"` and so on.

| Folder | Size | Used |
|---|---|---|
| `metrica` | 180 MB | yes |
| `idsse` | 2.6 GB | yes |
| `pff-world-cup-2022` | 5.7 GB | yes |
| `soccertrack` | 62 GB | prepared and searchable, not evaluated (D57) |
| `skillcorner` | 1.9 GB | no (D1) |

Each dataset keeps its own license (see the files in its folder). Do not make the Hugging Face copy
public without checking them.
