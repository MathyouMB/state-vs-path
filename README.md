<p align="center">
  <img src="assets/logo.png" alt="State vs. Path logo" width="112">
</p>

<h1 align="center">State vs. Path</h1>

<p align="center">
  <b>Is a moment in soccer about where everyone is, or how they got there?</b><br>
  A course project for <a href="https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/">COMP 5118, Trends in Big Data Management</a> (Carleton University, Fall 2026)
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/state-vs-path-still.png">
    <img src="assets/state-vs-path.gif" width="100%" alt="Two pitches, side by side, show the same five seconds of a possession: the ball is played back, then long down the right towards the final third. Each pitch is then searched with ball + team shape for the 20 most similar moments in 72 other matches: on the left by its path, the whole five seconds aligned in time, and on the right by its state, the last frame. The path's precedents follow a similar route but end spread over the pitch, and 9 of the 20 go on to reach the final third. The state's come from all over but end where this one ends, at the edge of the final third, and 19 of the 20 reach it. Then the real continuation is shown: it reaches the final third.">
  </picture>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="experiments">Experiments and results</a> ·
  <a href="#distance-functions-as-json">Distance functions as JSON</a> ·
  <a href="#using-the-cli">Using the CLI</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#what-is-where">What is where</a> ·
  <a href="#development">Development</a> ·
  <a href="#getting-the-data">Getting the data</a>
</p>

Coaches reason by precedent: *we've been here before, so what happened next?* This project
finds the past moments most like a given one, across 73 matches of tracking data, and uses what
happened after them as a forecast.

But what makes two moments alike? We tried two answers:

- **Path:** play got there the same way. We compare the last 5 s, aligned with dynamic time
  warping, as the lab's original [StratAlign](sources/stratalign_paper.pdf) does.
- **State:** everyone is in the same place right now. We compare only the last frame.

We describe a moment two ways, by the **ball** alone or by the **ball + team shape** (each
team's centre, spread, width and depth), and score how well each forecasts what happens next in
matches it has never seen.

**The state forecasts better.** With the teams included, comparing just the last frame beats
comparing the whole path, and the teams only help when compared that way.

> **See the experiments:** [`experiments/`](experiments) holds E1 to E4, each with its question,
> JSON configs, exact commands, logs and results. The [key results](experiments/README.md) gathers
> their headline numbers on one page.

That raises a question of its own: is forecasting what happens next the right test? A
representation can predict outcomes well and still miss how play unfolded, which is much of what
makes two situations tactically alike.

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
| [`search`](#svp-search-and-svp-figure) | Finds the precedents of one moment and prints their forecasts | the terminal |
| [`figure`](#svp-search-and-svp-figure) | Draws the same search on a pitch | `outputs/figures/` |
| [`benchmark`](#svp-benchmark) | Times nearest-neighbour search on corpora up to 10⁶ situations | `outputs/benchmarks/` |
| [`feature-ablation`](#svp-feature-ablation) | Runs experiment E4, which other feature groups matter | `experiments/e4/` |

## Distance functions as JSON

A distance function is a JSON file. This is ball + team shape, compared along the path
([`experiments/e1/configs/ball_team_shape.json`](experiments/e1/configs/ball_team_shape.json)):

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

| Key | Meaning |
|---|---|
| `name` | Its name in the results; not a built-in method's name. |
| `time` | `last_frames`: `null` compares all 5 s (the path), `1` only the last frame (the state). `feature_frames` (optional): compute the features from only the last frames, so nothing before them changes a compared value. `band_frames`: how far DTW may shift frames (`0` turns it off). |
| `frame_cost` | `"euclidean"` or `"weighted_rms"` (each group's RMS difference, weighted). |
| `groups` | The feature groups, each with a weight and every feature's scale. The groups are in [`docs/methods/features.md`](docs/methods/features.md). |

The state version is the same file with `"last_frames": 1, "feature_frames": 1`
([`experiments/e2/configs/last_1frame/`](experiments/e2/configs/last_1frame)), so the teams are
read from the last frame alone (D64). To try your own:

```bash
uv run svp spec ball > my_config.json      # a starting point; change "name" and anything else
uv run svp evaluate --methods ball --distance-specs my_config.json
```

The full format is in [`docs/methods/distance_specs.md`](docs/methods/distance_specs.md).

## Using the CLI

Run `uv run svp <command> --help` for every option.

### `svp prepare`

Loads the raw data into `outputs/corpus/`. Run it once; prepared matches are skipped.

```bash
uv run svp prepare --datasets metrica idsse pff
```

### `svp evaluate`

Forecasts each situation from its 20 nearest situations in other matches, and scores the
forecasts. Each run is saved to its own folder in `outputs/evaluations/`.

```bash
# Path: the whole 5 s
uv run svp evaluate --methods ball --distance-specs experiments/e1/configs/ball_team_shape.json

# State: the last frame
uv run svp evaluate --methods ball --last-seconds ball=0.04 \
  --distance-specs experiments/e2/configs/last_1frame/ball_team_shape.json
```

Useful options: `--matches development|test`, `--targets`, `--k`, `--name`.

### `svp search` and `svp figure`

The precedents of one moment, printed or drawn on a pitch. They take built-in distances only.

```bash
uv run svp search --match DFL-MAT-J03WOH --period 2 --at 38:56 --methods ball
uv run svp figure --match DFL-MAT-J03WOH --period 2 --at 38:56 --methods ball
```

### `svp benchmark`

Times nearest-neighbour search on corpora of up to 10⁶ situations.

```bash
uv run svp benchmark --method ball
```

### `svp feature-ablation`

Runs experiment E4. See [`experiments/e4/`](experiments/e4/README.md).

### The web pages

```bash
uv run python -m live_browser --open         # replay a match and search it as it plays
uv run python -m evaluation_browser --open   # browse evaluate runs
uv run python -m benchmark_browser --open    # browse benchmark runs
```

## Reproducing the paper

Each experiment is a folder with its question, JSON configs, exact commands, logs and results.
Their headline numbers, with confidence intervals, are on one page in
[`experiments/README.md`](experiments/README.md).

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
| [`scripts/`](scripts) | The quality gate (`check.sh`) and the scripts that draw this page's animation. |
| `data/raw/` | The raw datasets, not in Git (see below). Read-only. |
| `outputs/` | Everything the CLI writes: the prepared corpus, evaluations, figures, benchmarks. Not in Git. |

The code is hexagonal (ports and adapters): the core touches no files or plots, and imports
only point inward. [`src/README.md`](src/README.md) draws how the packages depend on each other
and what each command calls, and every package has a README of its own.

## Development

```bash
uv sync                               # dependencies, including the dev tools
git config core.hooksPath .githooks   # run the quality gate before every commit
scripts/check.sh                      # ruff, mypy, import contracts, tests
```

The animation at the top is drawn from the prepared corpus by
`uv run python scripts/readme_hero.py` (as SVG), then turned into the GIF and PNGs the README
shows by `uv run python scripts/readme_hero_gif.py`, which needs Chrome and ffmpeg. Rules for AI coding agents, and the guardrails that enforce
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
| `soccertrack` | 62 GB | prepared and searchable, not evaluated |
| `skillcorner` | 1.9 GB | no |

Each dataset keeps its own license (see the files in its folder). Do not make the Hugging Face copy
public without checking them.
