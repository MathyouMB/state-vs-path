# match_ports

What the core asks of the outside, in its own words: where whole matches come from. The core
imports these protocols and never the code behind them.

| port | what it gives | the adapter behind it |
|---|---|---|
| `MatchStore` (`match_store.py`) | the prepared matches: list them, load one | `prepared_corpus.PreparedCorpus` |

Whoever runs the core, `cli` or the live browser, chooses the adapter and passes it in:

```python
from pathlib import Path

from prepared_corpus import PreparedCorpus
from situation_corpus import load_corpus

corpus = load_corpus(PreparedCorpus(Path("outputs/corpus")), ["metrica"])
```

An adapter names its port (`class PreparedCorpus(MatchStore)`), so mypy checks that it answers
everything the core asks. A test can pass any object with the same methods.

**Results and figures have no port.** The core never calls out to save or draw anything. It
returns its results.
