"""What the core asks of the outside. A driven adapter implements each port."""

from .match_source import MatchSource
from .match_store import MatchStore

__all__ = [
    "MatchSource",
    "MatchStore",
]
