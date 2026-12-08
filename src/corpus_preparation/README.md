# corpus_preparation

Raw matches in, matches in one format out: what `stratalign prepare` does.

- `prepare.py`: `prepare_corpus(sources, store)` loads every match of the raw datasets and saves
  it, skipping the ones already there unless `overwrite` is set. It reports each match as a
  `PrepareStep`.

It knows neither the providers' formats nor the files it fills. The datasets are `MatchSource`s
and the corpus is a `MatchStore` (`match_ports`), and `cli` chooses both:

```python
from pathlib import Path

from corpus_preparation import prepare_corpus
from dataset_loaders import raw_sources
from prepared_corpus import PreparedCorpus

prepare_corpus(
    raw_sources(Path("data/raw"), ["metrica", "idsse"]), PreparedCorpus(Path("outputs/corpus"))
)
```

**Synthetic play stays out of the corpus (D15, D34).** `raw_sources` gives either corpus datasets
or, with `synthetic=True`, synthetic ones, never both, and `cli` saves the synthetic ones in a
folder of their own.
