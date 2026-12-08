# prepared_corpus

Writes and reads the prepared corpus: the matches of every dataset, on disk in one format.
(The research program and the proposal call it the *unified corpus*, P4-a.) Nothing else
touches these files (D42). It is the `MatchStore` behind the core (`match_ports`), and imports
only that port and `soccer_situation_domain`, so reading a match needs neither the raw data nor
the provider parsers in `dataset_loaders`.

```python
from pathlib import Path

from prepared_corpus import list_prepared

for prepared in list_prepared(Path("outputs/corpus"), ["metrica", "idsse"]):
    match = prepared.load()  # a soccer_situation_domain Match
```

- `matches.py`: one folder per match, `<corpus>/<dataset>/<match_id>/`, with a `match.json`
  (readable metadata and events) and a `tracking.npz` (the arrays, exactly as loaded). The
  module docstring describes both files.
  - `write_match(match, dataset, corpus_dir)` saves a `Match`, and `read_match(folder)` gives
    an equal one back, with read-only arrays.
  - `list_prepared(corpus_dir, datasets)` finds the matches that were written completely, as
    `PreparedMatch`es that load on request. `is_prepared` looks for one match.
  - `PreparedCorpus(folder)` is all of that as the `MatchStore` the core is handed.
  - `PreparedMatchError` means the folder is unfinished, or was written with another
    `SCHEMA_VERSION` or frame rate.

**What fills it:** `stratalign prepare`, through `dataset_loaders.prepare`.

**What is in it:** whole matches, not situations. Possessions and 5 s situations are cut from
the matches afterwards (`evaluation.corpus`), so a new situation length or outcome label
needs no new corpus (D12, D40).

**Synthetic play** (Google Research Football) is saved in the same format in a folder of its
own, `outputs/synthetic/`, and is not part of the corpus (D15, D34).
