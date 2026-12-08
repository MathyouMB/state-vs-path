"""The port to the prepared matches: whole matches, saved once and read many times.

``prepared_corpus`` keeps them on disk. The core is handed a ``MatchStore`` by whoever runs it
(``cli``, the live browser, a test), so it never knows where a match is kept.
"""

from collections.abc import Sequence
from typing import Protocol

from soccer_situation_domain import Match


class StoredMatch(Protocol):
    """One match of a store, found without loading it."""

    @property
    def dataset(self) -> str: ...

    @property
    def match_id(self) -> str: ...

    def load(self) -> Match: ...


class MatchStore(Protocol):
    """Whole matches, listed by dataset then match ID. ``str(store)`` says where they are."""

    def matches(self, datasets: Sequence[str] | None = None) -> Sequence[StoredMatch]: ...

    def has(self, dataset: str, match_id: str) -> bool: ...

    def save(self, match: Match, dataset: str) -> None: ...
