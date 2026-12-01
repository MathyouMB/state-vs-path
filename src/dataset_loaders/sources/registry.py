"""The corpus datasets by name: where each one lives under ``data/raw`` and how to load it.

The corpus is closed (docs/decisions.md, D9): Metrica, IDSSE, PFF World Cup 2022 and
SoccerTrack v2. ``SYNTHETIC_DATASETS`` holds simulated play (Google Research Football),
which is prepared apart from the corpus and never searched as precedents (D15, D34).
Every dataset is used the same way:

    dataset = DATASETS["pff"]
    for match_id in dataset.list_matches(raw_root):
        match = dataset.load_match(raw_root, match_id)

``raw_root`` is the ``data/raw`` directory; each dataset knows its own folder inside it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from soccer_situation_domain.match import Match

from . import grf, idsse, metrica, pff, soccertrack

METRICA_GAMES = ("Sample_Game_1", "Sample_Game_2")  # Game 3 uses another format (D2)


@dataclass(frozen=True)
class Dataset:
    """One corpus dataset: its name, its folder under ``data/raw``, and its loader."""

    name: str
    folder: str
    _list: Callable[[Path], list[str]]
    _load: Callable[[Path, str], Match]

    def raw_dir(self, raw_root: Path) -> Path:
        return Path(raw_root) / self.folder

    def list_matches(self, raw_root: Path) -> list[str]:
        """IDs of the matches whose raw files are all present."""

        return self._list(self.raw_dir(raw_root))

    def load_match(self, raw_root: Path, match_id: str) -> Match:
        return self._load(self.raw_dir(raw_root), match_id)


def _metrica_games(metrica_dir: Path) -> list[str]:
    return [game for game in METRICA_GAMES if (metrica_dir / game).is_dir()]


def _metrica_game(metrica_dir: Path, game: str) -> Match:
    return metrica.load_match(metrica_dir / game)


DATASETS: dict[str, Dataset] = {
    dataset.name: dataset
    for dataset in (
        Dataset("metrica", "metrica/data", _metrica_games, _metrica_game),
        Dataset("idsse", "idsse", idsse.list_matches, idsse.load_match),
        Dataset("pff", "pff-world-cup-2022", pff.list_matches, pff.load_match),
        Dataset("soccertrack", "soccertrack-v2", soccertrack.list_matches, soccertrack.load_match),
    )
}

SYNTHETIC_DATASETS: dict[str, Dataset] = {
    "grf": Dataset("grf", "grf_tracking_data", grf.list_matches, grf.load_match),
}
