"""Load SoccerTrack v2 matches into the same types as the Metrica loader.

SoccerTrack v2 has 10 full matches (two halves each) at 25 Hz. Per match ``<id>``:

    gsr/<id>/<id>_1st.json, _2nd.json     players in pitch metres, SoccerNet-GSR format (~2.7 GB each)
    ball/<id>_1st_ball.npz, _2nd_ball.npz ball x, y per frame
    bas/<id>/<id>_12_class_events.json    ball-action events (12 classes), frame-aligned
    raw/<id>/<id>_tracker_box_metadata.xml teams (home/away), players, pitch, period times

kloppy cannot read this format (docs/decisions.md, D2), so everything is parsed here.

Output types
------------
Until the loaders share common domain types, this returns Metrica's ``MetricaMatch``
and ``MetricaEvent``, so segmentation and everything after it run unchanged. Events
are translated into Metrica's event vocabulary (see ``_translate``).

Tracking
--------
- Players: ``bbox_pitch`` x/y_bottom_middle (the feet), read with a byte-level scan of
  the GSR JSON rather than a full parse (the files are multi-gigabyte). Every player in
  the match metadata has a slot; positions are NaN while a player is not annotated. The
  GSR files carry no referees and no ball. (``bbox_pitch_raw`` is identical.)
- Ball: the per-frame ball file. Per D8 it is used as delivered, although it is
  reconstructed by linear interpolation between event anchors (not observed), so inside
  a situation it can drift toward the next event. Results are reported with and without
  SoccerTrack.

Coordinates: centre origin, metres, x along the pitch. SoccerTrack's y axis points
*toward* the main camera (checked: pitch y grows down the image, pitch x to the right),
which is the mirror image of the convention used by the other loaders (y away from the
camera, as in PFF's specification and Metrica's documentation). y is negated for
players and ball, so situations are not mirrored left-to-right.

Frames and time: frames are SoccerTrack's own one-based, per-half frame numbers (the
GSR image suffix, which the ball file and the events also use), 25 Hz natively (D5).
``timestamps`` are on the match clock: ``(frame - 1) / 25`` plus the period's start
time from the match metadata. Only the two released halves are loaded.

Teams: GSR and the events label teams "left"/"right" for each half. Players carry a
provider ID whose team is in the match metadata, which also says which team is home.
"""

from __future__ import annotations

import json
import math
import mmap
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.tracking import TrackingSequence

from ._cache import MatchCache
from .metrica import MetricaEvent, MetricaMatch

FRAME_RATE_HZ = 25
HOME, AWAY = "Home", "Away"
HALVES = {1: "1st", 2: "2nd"}
PERIOD_NAMES = {1: "FIRST_HALF", 2: "SECOND_HALF"}
NOMINAL_HALF_S = 45 * 60
_NAN = float("nan")

_OBJECT = re.compile(
    rb'"image_id": "\d*?(\d{6})",\s*"track_id": -?\d+,\s*"supercategory": "object",\s*'
    rb'"category_id": \d+,\s*"attributes": \{\s*"role": "\w+",\s*"jersey": "[^"]*",\s*'
    rb'"team": "(\w+)",\s*"player_id": (\d+)\s*\},\s*"bbox_image": \{[^}]*\},\s*'
    rb'"bbox_pitch": \{[^}]*?"x_bottom_middle": ([-\d.eE]+),\s*"y_bottom_middle": ([-\d.eE]+)'
)
_ANY_OBJECT = re.compile(
    rb'"supercategory": "object",\s*"category_id"'
)  # annotations, not categories
_SEQ_LENGTH = re.compile(rb'"seq_length": (\d+)')
_FRAME_RATE = re.compile(rb'"frame_rate": ([\d.]+)')

PASSES = {"PASS", "HIGH PASS", "CROSS"}
RESTARTS = {"THROW IN", "FREE KICK"}
SHOTS = {"SHOT", "GOAL"}
CONTESTS = {"DRIVE", "PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK", "HEADER"}

_cache: MatchCache[MetricaMatch] = MatchCache()


# --- files ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Files:
    gsr: dict[int, Path]
    ball: dict[int, Path]
    events: Path
    metadata: Path

    def all(self) -> list[Path]:
        return [*self.gsr.values(), *self.ball.values(), self.events, self.metadata]


def _match_files(root: Path, match_id: str) -> _Files:
    return _Files(
        gsr={p: root / "gsr" / match_id / f"{match_id}_{h}.json" for p, h in HALVES.items()},
        ball={p: root / "ball" / f"{match_id}_{h}_ball.npz" for p, h in HALVES.items()},
        events=root / "bas" / match_id / f"{match_id}_12_class_events.json",
        metadata=root / "raw" / match_id / f"{match_id}_tracker_box_metadata.xml",
    )


def list_matches(root: Path) -> list[str]:
    """Match IDs under the SoccerTrack v2 directory that have every file needed."""

    gsr = Path(root) / "gsr"
    if not gsr.is_dir():
        return []
    ids = (p.name for p in gsr.iterdir() if p.is_dir())
    return sorted(i for i in ids if all(p.is_file() for p in _match_files(Path(root), i).all()))


# --- metadata --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Roster:
    home_ids: tuple[str, ...]
    away_ids: tuple[str, ...]
    side_of_player: dict[str, str]
    period_start_s: dict[int, float]


def _read_roster(path: Path) -> _Roster:
    root = ET.parse(path).getroot()
    side_of_team = {
        team.attrib["id"]: (HOME if team.attrib["side"] == "home" else AWAY)
        for team in root.findall("./teams/team")
    }
    if sorted(side_of_team.values()) != [AWAY, HOME]:
        raise ValueError(f"{path.name}: expected one home and one away team")
    side_of_player: dict[str, str] = {}
    ids: dict[str, list[str]] = {HOME: [], AWAY: []}
    for player in root.findall("./players/player"):
        side = side_of_team.get(player.attrib["teamId"])
        if side is None:
            raise ValueError(f"{path.name}: player {player.attrib['id']} has an unknown team")
        side_of_player[player.attrib["id"]] = side
        ids[side].append(player.attrib["id"])

    starts: dict[int, float] = {}
    match = root.find("match")
    periods = match.findall("period") if match is not None else []
    for number, name in PERIOD_NAMES.items():
        start = next(
            (p.attrib.get("matchTimeStart") for p in periods if p.attrib.get("period") == name),
            None,
        )
        value = float(start) / 1000 if start not in (None, "nan") else math.nan
        starts[number] = value if math.isfinite(value) else (number - 1) * NOMINAL_HALF_S
    return _Roster(tuple(ids[HOME]), tuple(ids[AWAY]), side_of_player, starts)


# --- tracking ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Half:
    frames: NDArray[np.int64]
    home: NDArray[np.float64]
    away: NDArray[np.float64]
    side_of_label: dict[str, str]  # "left"/"right" -> Home/Away in this half


def _scan_half(path: Path, roster: _Roster) -> _Half:
    """Player positions from one GSR half, y negated to the shared convention."""

    slot = {pid: (HOME, i) for i, pid in enumerate(roster.home_ids)}
    slot |= {pid: (AWAY, i) for i, pid in enumerate(roster.away_ids)}
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        head = data[:8192]
        length, rate = _SEQ_LENGTH.search(head), _FRAME_RATE.search(head)
        if length is None or rate is None:
            raise ValueError(f"{path.name}: no seq_length/frame_rate in the GSR info block")
        if float(rate.group(1)) != FRAME_RATE_HZ:
            raise ValueError(f"{path.name}: frame rate {rate.group(1).decode()}, expected 25")
        n = int(length.group(1))
        players = {
            HOME: np.full((n, len(roster.home_ids), 2), np.nan),
            AWAY: np.full((n, len(roster.away_ids), 2), np.nan),
        }
        labels: Counter[tuple[str, str]] = Counter()
        matched = 0
        for frame, label, player, x, y in _OBJECT.findall(data):
            matched += 1
            pid = player.decode()
            if pid not in slot:
                raise ValueError(f"{path.name}: player {pid} is not in the match metadata")
            side, index = slot[pid]
            row = int(frame) - 1
            if not 0 <= row < n:
                raise ValueError(f"{path.name}: frame {int(frame)} outside 1..{n}")
            players[side][row, index] = float(x), -float(y)
            labels[(label.decode(), side)] += 1
        expected = len(_ANY_OBJECT.findall(data))
    if matched != expected:
        raise ValueError(f"{path.name}: parsed {matched} of {expected} object annotations")

    side_of_label: dict[str, str] = {}
    for label in {label for label, _ in labels}:
        home, away = labels[(label, HOME)], labels[(label, AWAY)]
        side_of_label[label] = HOME if home >= away else AWAY
    if sorted(side_of_label.values()) != [AWAY, HOME]:
        raise ValueError(f"{path.name}: team labels {dict(labels)} do not split into home/away")
    return _Half(np.arange(1, n + 1, dtype=np.int64), players[HOME], players[AWAY], side_of_label)


def _read_ball(path: Path, n: int) -> NDArray[np.float64]:
    """(n, 2) ball positions by one-based frame, y negated to the shared convention."""

    with np.load(path) as archive:
        frames = archive["frame"].astype(np.int64)
        x = archive["x"].astype(np.float64)
        y = archive["y"].astype(np.float64)
        if bool(archive["y_flipped"]):
            raise ValueError(f"{path.name}: y_flipped is set; the convention check does not apply")
    if np.any((frames < 1) | (frames > n)):
        raise ValueError(f"{path.name}: ball frames outside 1..{n}")
    ball = np.full((n, 2), np.nan)
    ball[frames - 1, 0] = x
    ball[frames - 1, 1] = -y
    return ball


# --- events --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Record:
    type: str
    subtype: str | None
    team: str


def _translate(label: str, team: str, on_ball: str | None) -> list[_Record]:
    """Metrica-vocabulary records for one SoccerTrack (BAS) action.

    BAS has no pass outcomes, no fouls and no kick-off/corner/goal-kick classes, so
    possession changes are mostly seen as the other team's next action. Mapping:
        PASS, HIGH PASS, CROSS        PASS
        THROW IN, FREE KICK           SET PIECE, then PASS
        SHOT, GOAL                    SHOT (GOAL as subtype)
        DRIVE, TACKLE, BLOCK, HEADER  RECOVERY if the other team is on the ball;
                                      dropped otherwise (a carry is not a pass)
        OUT                           BALL OUT, credited to the team last on the ball
    ``on_ball`` is the team of the previous on-ball action.
    """

    if label == "OUT":
        return [_Record("BALL OUT", None, on_ball)] if on_ball else []
    if label in RESTARTS:
        return [_Record("SET PIECE", label, team), _Record("PASS", label, team)]
    if label in PASSES:
        return [_Record("PASS", label, team)]
    if label in SHOTS:
        return [_Record("SHOT", label, team)]
    if label in CONTESTS and on_ball is not None and team != on_ball:
        return [_Record("RECOVERY", label, team)]
    return []


def _convert_events(
    actions: Sequence[Mapping[str, Any]],
    frames: Mapping[int, NDArray[np.int64]],
    sides: Mapping[int, Mapping[str, str]],
    side_of_player: Mapping[str, str],
) -> tuple[MetricaEvent, ...]:
    converted: list[MetricaEvent] = []
    on_ball: str | None = None
    keyed = sorted(actions, key=lambda a: (int(str(a["gameTime"]).split("-")[0]), int(a["frame"])))
    for action in keyed:
        period = int(str(action["gameTime"]).split("-")[0])
        if period not in frames:
            continue
        player = str(action["player_id"]) if action.get("player_id") not in (None, "") else None
        team = (
            side_of_player[player]
            if player is not None and player in side_of_player
            else sides[period].get(str(action.get("team")))
        )
        if team is None:
            continue
        first, last = int(frames[period][0]), int(frames[period][-1])
        frame = min(max(int(action["frame"]), first), last)
        for record in _translate(str(action["label"]), team, on_ball):
            if record.type != "BALL OUT":
                on_ball = record.team
            converted.append(
                MetricaEvent(
                    team=record.team,
                    type=record.type,
                    subtype=record.subtype,
                    period=period,
                    start_frame=frame,
                    start_time=(frame - 1) / FRAME_RATE_HZ,
                    end_frame=None,
                    end_time=None,
                    from_player=player if record.type != "BALL OUT" else None,
                    to_player=None,
                    start_x=_NAN,
                    start_y=_NAN,
                    end_x=_NAN,
                    end_y=_NAN,
                )
            )
    return tuple(converted)


# --- public entry point --------------------------------------------------------------


def load_match(root: Path, match_id: str) -> MetricaMatch:
    """Load one SoccerTrack v2 match, e.g. ``load_match(Path("data/raw/soccertrack-v2"), "117092")``.

    Cached in memory per process like the other loaders: loading the same match again
    returns the same object (arrays read-only) until one of its files changes.
    """

    files = _match_files(Path(root), str(match_id))
    missing = [p.name for p in files.all() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"SoccerTrack v2 match {match_id} is missing {missing} under {root}"
        )
    return _cache.get(files.all(), lambda: _parse_match(str(match_id), files))


def _parse_match(match_id: str, files: _Files) -> MetricaMatch:
    roster = _read_roster(files.metadata)
    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, NDArray[np.int64]] = {}
    sides: dict[int, dict[str, str]] = {}
    for period in HALVES:
        half = _scan_half(files.gsr[period], roster)
        ball = _read_ball(files.ball[period], len(half.frames))
        tracking[period] = TrackingSequence(
            timestamps=(half.frames - 1) / FRAME_RATE_HZ + roster.period_start_s[period],
            ball=ball,
            home_players=half.home,
            away_players=half.away,
        )
        frames[period] = half.frames
        sides[period] = half.side_of_label

    actions = json.loads(files.events.read_text(encoding="utf-8"))["actions"]
    events = _convert_events(actions, frames, sides, roster.side_of_player)

    known = set(roster.home_ids) | set(roster.away_ids)
    unknown = {e.from_player for e in events if e.from_player and e.from_player not in known}
    if unknown:
        raise ValueError(f"events reference players not in the match metadata: {sorted(unknown)}")

    return MetricaMatch(
        match_id=match_id,
        home_player_ids=roster.home_ids,
        away_player_ids=roster.away_ids,
        tracking=tracking,
        frames=frames,
        events=events,
    )
