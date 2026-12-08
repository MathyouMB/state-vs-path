"""The port to the raw data: a dataset's matches as its provider delivers them.

``dataset_loaders`` parses them. Only ``corpus_preparation`` reads raw matches; everything else
reads the prepared ones (``match_store``).
"""

from collections.abc import Sequence
from typing import Protocol

from soccer_situation_domain import Match


class MatchSource(Protocol):
    """One raw dataset: its name, which matches it has, and each of them loaded."""

    @property
    def dataset(self) -> str: ...

    def list_matches(self) -> Sequence[str]: ...

    def load_match(self, match_id: str) -> Match: ...
