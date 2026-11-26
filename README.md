<p align="center">
  <img src="assets/logo.svg" alt="P4A logo" width="128">
</p>

<h1 align="center">P4A</h1>

## Development

```bash
uv sync                               # install dependencies, including dev tools
git config core.hooksPath .githooks   # run the quality gate before every commit
scripts/check.sh                      # ruff, mypy, import contracts, tests
```

Rules for AI coding agents, and the guardrails that enforce them, are in
[AGENTS.md](AGENTS.md).

## Getting the data

The raw datasets are not in Git (`data/raw/` is ignored). They are stored in a
private Hugging Face dataset,
[`MathyouMB/p4a-raw`](https://huggingface.co/datasets/MathyouMB/p4a-raw)
(~71 GB). You need a Hugging Face account that has been given access to it.

```bash
pip install -U huggingface_hub   # provides the `hf` CLI
hf auth login                    # paste a token from https://huggingface.co/settings/tokens
hf download MathyouMB/p4a-raw --repo-type dataset --local-dir data/raw
```

Run the download from the repository root. It resumes if interrupted, so just
re-run the same command. The result is one folder per dataset:

| Folder | Size |
|---|---|
| `soccertrack-v2` | 62 GB |
| `pff-world-cup-2022` | 4.0 GB |
| `idsse` | 2.6 GB |
| `skillcorner` | 1.9 GB |
| `metrica` | 180 MB |
| `soccertrack` | 40 MB |

To fetch only some datasets, add one `--include` per folder, e.g.
`--include "metrica/*" --include "skillcorner/*"`.

Each dataset keeps its original license (see the `LICENSE`/`README` files in
its folder). Do not make the Hugging Face copy public without checking them.

## Data inspector

Prints a quick, human-readable summary of each raw dataset in `data/raw/`:
sampling rate, IDs, coordinates, ball, events, and an example frame. It only
reads a few frames and never modifies the data.

```bash
python3 -B scripts/inspect_datasets.py               # all datasets
python3 -B scripts/inspect_datasets.py skillcorner   # one (or several) by name
```

Dataset names: `metrica`, `skillcorner`, `idsse`, `soccertrack`,
`soccertrack_v2`, `pff`. Needs only the Python standard library.
