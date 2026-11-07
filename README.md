# P4A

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
