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
    <img src="assets/state-vs-path.svg" width="100%" alt="Two pitches, side by side, show the same five seconds of a possession: the ball is played back, then long down the right towards the final third. Each pitch is then searched with ball + team shape for the 20 most similar moments in 72 other matches: on the left by its path, the whole five seconds aligned in time, and on the right by its state, the last frame. The path's precedents follow a similar route but end spread over the pitch, and 9 of the 20 go on to reach the final third. The state's come from all over but end where this one ends, at the edge of the final third, and 19 of the 20 reach it. Then the real continuation is shown: it reaches the final third.">
  </picture>
</p>

Coaches reason by precedent: *we have been in a situation like this before, so what happened
next?* This project searches 73 matches of tracking data (all 22 players and the ball, 25 times a
second) for the moments most like a given one, and turns what happened after them into a forecast.

The question in the name is what "most like" should mean:

- **The path:** two moments are alike if play got there the same way. The whole 5 s are compared
  frame by frame, aligned with dynamic time warping (DTW). This is how trajectory search usually
  works, including the lab's original [StratAlign](sources/stratalign_paper.pdf).
- **The state:** two moments are alike if everyone is in the same place *now*. Only the last
  frame is compared. How they got there does not count.

We compare two descriptions of a moment, each both ways:

- **Ball only** (`ball`): where the ball is.
- **Ball + team shape** (`ball_team_shape`): the ball, and each team's centre, compactness, width
  and depth.

We judge them by which one's precedents **forecast what happens next** better, in matches the
search has never seen: the next action, how the possession ends, and whether the ball reaches the
final third. **Team shape helps only as a state.** Compared along the whole path, it adds nothing
to the ball, and hurts on the final third. Compared at the last frame, it beats ball only on the
next action and on how the possession ends, and ball + team shape at the last frame is the best
of the 14 configurations on all three outcomes. Ball only hardly changes either way
([`experiments/e2`](experiments/e2/README.md)). The animation above is one moment, picked to show
the difference; the table is over 7,415.

| Brier score at k = 20 (lower is better) | Ball, path | Ball, state | Ball + team shape, path | Ball + team shape, state |
|---|---|---|---|---|
| Next action | 0.3852 | 0.3874 | 0.3854 | **0.3685** |
| Possession end | 0.5248 | 0.5226 | 0.5249 | **0.5144** |
| Final third | 0.3672 | 0.3602 | 0.3768 | **0.3561** |

## About this project

This is a term project for [COMP 5118](sources/comp5118_course_page.html), taught by Dr. Ahmed
El-Roby. It is the course-sized first part (P4-a) of Project 4 in the CARDS lab's research program,
*From Pixels to Decisions* ([`sources/`](sources/README.md)). The program calls Project 4
StratAlign 2.0; that name is kept for the lab's later, publishable work, and this repository is
named after its paper, *State vs. Path: Evaluating Outcome-Predictive Validity in Multi-Agent
Tactical Precedent Retrieval* (D62).

What it is, and is not:

- It is a working search engine (`svp`), the evaluation behind the paper, and the experiments the
  paper reports, each reproducible from one folder.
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
uv sync                                                # install
uv run svp prepare --datasets metrica idsse pff        # raw data -> outputs/corpus/ (once)
uv run svp evaluate --methods ball \
  --distance-specs experiments/e1/configs/ball_team_shape.json   # ball vs ball + team shape
```

`svp` is the whole project from the command line. `uv run svp --help` lists the commands, and
`uv run svp <command> --help` gives every option of one.

| Command | What it does | Writes to |
|---|---|---|
| [`prepare`](#svp-prepare) | Loads the raw datasets into one shared format | `outputs/corpus/` |
| [`evaluate`](#svp-evaluate) | Scores how well each distance's precedents forecast what happens next | `outputs/evaluations/` |
| [`spec`](#distance-functions-as-json) | Prints a built-in distance as a JSON config | the terminal |
| [`search`](#svp-search) | Finds the precedents of one moment and prints their forecasts | the terminal |
| [`figure`](#svp-figure) | Draws the same search on a pitch | `outputs/figures/` |
| [`benchmark`](#svp-benchmark) | Times nearest-neighbour search on corpora up to 10⁶ situations | `outputs/benchmarks/` |
| [`feature-ablation`](#svp-feature-ablation) | Runs experiment E4, which other feature groups matter | `experiments/e4/` |

## Distance functions as JSON

A distance function, the thing that says how alike two moments are, is a JSON file. These are the
two this project compares, from [`experiments/e1/configs/`](experiments/e1/configs) (spread over more
lines here; the files keep each group on one):

```json
{
  "name": "ball",
  "time": {"kind": "dtw", "band_frames": 10, "last_frames": null},
  "frame_cost": "euclidean",
  "groups": [
    {
      "group": "ball_position",
      "weight": 1.0,
      "features": {"ball_x": {"scale": 1.0}, "ball_y": {"scale": 1.0}}
    }
  ]
}
```

```json
{
  "name": "ball_team_shape",
  "time": {"kind": "dtw", "band_frames": 10, "last_frames": null},
  "frame_cost": "weighted_rms",
  "groups": [
    {
      "group": "ball_position",
      "weight": 1.0,
      "features": {"ball_x": {"scale": 105.0}, "ball_y": {"scale": 68.0}}
    },
    {
      "group": "team_centroids",
      "weight": 1.0,
      "features": {
        "att_centroid_x": {"scale": 105.0}, "att_centroid_y": {"scale": 68.0},
        "def_centroid_x": {"scale": 105.0}, "def_centroid_y": {"scale": 68.0}
      }
    },
    {
      "group": "team_compactness",
      "weight": 1.0,
      "features": {
        "att_compactness": {"scale": 62.5479815821422},
        "def_compactness": {"scale": 62.5479815821422}
      }
    },
    {
      "group": "team_extent",
      "weight": 1.0,
      "features": {
        "att_width": {"scale": 68.0}, "def_width": {"scale": 68.0},
        "att_depth": {"scale": 105.0}, "def_depth": {"scale": 105.0}
      }
    }
  ]
}
```

Every config has these four keys, all required:

| Key | What it says |
|---|---|
| `name` | What the distance is called in the results. A config passed to `evaluate` cannot take a built-in method's name, so `ball.json` above is the built-in `ball` written out, and is run as `--methods ball`. |
| `time` | How the frames of two 5 s situations are lined up. See below. |
| `frame_cost` | How two frames are compared. `"euclidean"`: the straight-line distance over every feature after scaling (the weights play no part). `"weighted_rms"`: each group's root-mean-square difference, then the weighted mean over the groups. |
| `groups` | The feature groups compared, in order. Each is `{"group": name, "weight": w, "features": {...}}` and lists **every** feature of its group as `{"scale": s}`, the number its raw value is divided by. A weight of 0 leaves a group out of the cost. |

**`time` is where path and state differ.** It is `{"kind": "dtw", "band_frames": B, "last_frames": L}`:

| Setting | Meaning | Path | State |
|---|---|---|---|
| `last_frames` | Compare only the last `L` frames of each situation. `null` compares all 125 (5 s at 25 Hz). | `null` | `1` |
| `band_frames` | Align the frames with DTW, letting frame *t* of one situation match frames up to `B` away in the other (10 frames = 0.4 s). `0` compares frame *t* with frame *t* only. | `10` | `10` (one frame has nothing to align) |
| `feature_frames` | Optional. Compute the features from the last `F` frames only (`F` ≥ `L`), so that nothing earlier can change them. | | `1` for a strict state |

So the state version of `ball_team_shape` is the same file with `"last_frames": 1`:
[`experiments/e2/configs/last_1frame/ball_team_shape.json`](experiments/e2/configs/last_1frame/ball_team_shape.json).
E2 has a folder for each window in between (4, 3, 2, 1 and 0.2 s).

**The feature groups** used above. The others, such as pressure on the ball carrier or each team's
velocity, are listed in [`docs/methods/features.md`](docs/methods/features.md).

| Group | Features | Usual scale |
|---|---|---|
| `ball_position` | `ball_x`, `ball_y` | 105, 68 m (the pitch) |
| `team_centroids` | `att_centroid_x`, `att_centroid_y`, `def_centroid_x`, `def_centroid_y`: each team's mean outfield position | 105, 68 m |
| `team_compactness` | `att_compactness`, `def_compactness`: how spread out each team is | 62.5 m (half the pitch diagonal) |
| `team_extent` | `att_width`, `def_width`, `att_depth`, `def_depth` | 68, 105 m |

Positions are in metres from the centre spot, with the team in possession attacking towards +x
(`att_` is that team, `def_` the other). Two things are the same for every config and are not
keys: each comparison also tries the query mirrored left to right and keeps the nearer (D29), and
a config that reads anything but the ball needs both teams tracked. An unknown key, group or
feature, a group that does not list all its features, or a value of the wrong type is an error
that names it.

**Writing your own.** Print a built-in config, or copy one of the files above, change it, and
evaluate it next to the others:

```bash
uv run svp spec ball > my_configs/ball_last_2s.json   # set "name": "ball_last_2s", "last_frames": 50
uv run svp evaluate --methods ball --distance-specs my_configs/*.json --matches development
```

Each file is compared under its own `name`, and the run's `evaluation.json` records the configs it
used. The rest of the format, and the checks that a config gives exactly the same results as the
built-in method it describes, are in [`docs/methods/distance_specs.md`](docs/methods/distance_specs.md).

## Using the CLI

### `svp prepare`

Reads each match through its dataset's loader, puts it in one coordinate system (metres from the
centre spot, 25 Hz) and saves it as `outputs/corpus/<dataset>/<match>/`, a `match.json` and a
`tracking.npz`. This is the *prepared corpus* every other command reads. Matches already prepared
are skipped, so run it once.

```bash
uv run svp prepare --datasets metrica idsse pff       # the paper's 73 matches
uv run svp prepare --datasets metrica                 # just Metrica (2 matches, a minute)
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus   # elsewhere
```

### `svp evaluate`

The experiment behind every number in the paper. Each situation is the first 5 s of a possession.
For every situation, its k nearest situations from other matches (leave one match out) forecast
three outcomes, and the forecasts are scored against what happened by Brier score and log-loss,
against the base rate and against `ball`. Differences come with paired-bootstrap intervals.

```bash
# The path: ball only and ball + team shape over the whole 5 s (E1)
uv run svp evaluate --methods ball \
  --distance-specs experiments/e1/configs/ball_team_shape.json \
  --classifiers --name path

# The state: both at the last frame (E2)
uv run svp evaluate --methods ball --last-seconds ball=0.04 \
  --distance-specs experiments/e2/configs/last_1frame/ball_team_shape.json \
  --classifiers --name state
```

`--last-seconds ball=0.04` runs the built-in `ball` with `"last_frames": 1`, so the comparisons
against ball only are drawn at the last frame too. The options worth knowing:

- **What to compare:** `--methods` (built-in distances), `--distance-specs FILE...` (JSON
  configs), `--classifiers` (a gradient-boosting baseline; give none to skip it), `--targets`.
- **Path or state, for a built-in method:** `--last-seconds ball=0.04` compares only its last
  frame, and `--band-seconds ball=0` turns DTW off. `--situation-seconds 3` uses shorter
  situations.
- **Which data:** `--datasets`, `--matches development|test` (the D39 split), `--corpus`.
- **The protocol:** `--k` (default 20), `--k-grid`, `--prior-strength`, `--bootstrap-resamples`,
  `--seed`. The defaults were fixed in advance (D6).
- **The options from a file:** `--config run.toml`.

Each run gets its own folder, `outputs/evaluations/<date>_<time>_<name>/`, so earlier results are
kept. It holds `evaluation.json` (the command, git commit, package versions, settings and
distance configs), `scores.csv`, `comparisons.csv` and a calibration plot. Open them in the
evaluation browser (below).

### `svp search`

Takes the possession in progress at one moment of a match, and finds its 20 nearest situations in
*other* matches. It prints them, and what happened after them as a forecast of the next action,
how the possession ends and whether the ball reaches the final third.

```bash
uv run svp search --match DFL-MAT-J03WOH --period 2 --possessions   # list a period's possessions
uv run svp search --match DFL-MAT-J03WOH --period 2 --at 38:56 --methods ball   # the animation's moment
uv run svp search --match Sample_Game_1 --period 2 --at 6:19.1 --methods ball --json
```

`--at` is the time into the period (`MM:SS`, `MM:SS.s` or seconds). `search`, `figure` and the
live browser take built-in distances only (`--methods`), not JSON configs, so of the two compared
here they can search with `ball`.

### `svp figure`

The same search, saved as a PNG: the query, then its three nearest precedents.

```bash
uv run svp figure --match DFL-MAT-J03WOH --period 2 --at 38:56 --methods ball
```

### `svp benchmark`

Times exact k-nearest-neighbour search on corpora grown to 10⁴, 10⁵ and 10⁶ situations with
augmented copies (for speed only, D15), and checks a few answers against exhaustive search.

```bash
uv run svp benchmark --method ball
uv run svp benchmark --method ball --sizes 10000 100000 --threads 12
```

### `svp feature-ablation`

Experiment E4 goes beyond team shape: which other feature groups help, as a state or along the
path. Its pre-registered protocol, exact commands and results are in
[`experiments/e4/`](experiments/e4/README.md).

### The web pages

Three local pages sit beside the CLI. Each serves a folder of `outputs/` and opens a browser.

```bash
uv run python -m live_browser --open         # replay a match and search it as it plays
uv run python -m evaluation_browser --open   # read and overlay svp evaluate runs
uv run python -m benchmark_browser --open    # read and overlay svp benchmark runs
```

## Reproducing the paper

Each experiment is a folder with its question, JSON configs, exact commands, logs and results
(D58):

| Folder | Question | Answer, in short |
|---|---|---|
| [`experiments/e1`](experiments/e1/README.md) | Does team shape help over the ball alone? | Not when the whole path is compared. |
| [`experiments/e2`](experiments/e2/README.md) | How much of the 5 s should be compared? | Less is better: team shape helps only near the last frame, and is best there on all three outcomes. |
| [`experiments/e3`](experiments/e3/README.md) | Does DTW matter? | Barely: at most 0.003 Brier. |
| [`experiments/e4`](experiments/e4/README.md) | Which other feature groups help? | The players around the ball and the teams' motion, compared at one frame. |

```bash
uv run svp prepare --datasets metrica idsse pff --out outputs/experiments/corpus
OUT=outputs/experiments/e2 experiments/e2/run.sh       # for example, E2's seven windows (~15 min)
```

## What is where

| Folder | What it holds |
|---|---|
| [`src/core/domain/`](src/core/domain) | The football and the methods: possessions and situations, attacking direction, the features, the engine that turns a JSON config into a distance, and nearest-neighbour search. Depends on nothing else in the project. |
| [`src/core/ports/`](src/core/ports) | What the core asks of the outside, such as a store of matches. |
| [`src/core/application/`](src/core/application) | What you can do with it: build the corpus, evaluate, search one moment. |
| [`src/adapters/driving/`](src/adapters/driving) | What calls the core: the `svp` command and the three web pages. |
| [`src/adapters/driven/`](src/adapters/driven) | What the core is connected to: the dataset loaders, the prepared corpus on disk, run records and plots. |
| [`tests/`](tests) | The tests, in the same folders as `src/`. |
| [`experiments/`](experiments) | E1 to E4, the paper's experiments, with their JSON configs, each reproducible from its folder. |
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
