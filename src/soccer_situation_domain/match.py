"""A match as every dataset loader delivers it: per-period tracking plus an event feed.

All four corpus datasets (Metrica, IDSSE, PFF, SoccerTrack v2) are loaded into these
types, already normalised (docs/decisions.md, D5):

- positions in metres, centre origin, x along the pitch, y pointing up (105 x 68 m);
- 25 Hz on every dataset (see ``tracking.FRAME_RATE_HZ``);
- attacking direction left as recorded: teams swap ends at half-time. Orientation is
  applied per situation (``pitch_orientation``), because it depends on which team has
  the ball.

Event vocabulary
----------------
Every loader translates its provider's events into the nine ``EventType`` classes. They
are the classes of Metrica's event feed, the first dataset loaded, and the values keep
Metrica's spelling so derived labels (a possession's ``start_reason``/``end_reason``) read
the same. Possession segmentation (``segmentation.possessions``) is defined on them.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from .tracking import TrackingSequence

HOME = "Home"
AWAY = "Away"


class EventType(Enum):
    """What an event records, in the shared vocabulary every loader maps onto."""

    SET_PIECE = "SET PIECE"  # a restart: kick-off, free kick, corner, throw-in, goal kick, ...
    RECOVERY = "RECOVERY"  # ball won, or picked up at a dead-ball restart
    PASS = "PASS"  # a completed pass (or one whose outcome the provider leaves open)
    BALL_LOST = "BALL LOST"  # possession lost: a failed pass, a lost dribble, ...
    BALL_OUT = "BALL OUT"  # the ball left the pitch
    SHOT = "SHOT"
    FAULT_RECEIVED = "FAULT RECEIVED"  # fouled: play stops, the team keeps the ball
    CHALLENGE = "CHALLENGE"  # a duel; recorded for both players, so it decides nothing
    CARD = "CARD"


@dataclass(frozen=True)
class MatchEvent:
    """One event, in the shared vocabulary.

    team is ``HOME`` or ``AWAY``. Frames are on the 25 Hz grid of ``Match.frames`` and
    times are seconds on the match clock. end_frame and end_time are None for
    instantaneous events (a restart) or when the provider records no end. Coordinates
    are in pitch metres, NaN when absent. subtype is the provider's own detail (e.g.
    "KICK OFF", a shot outcome) and is not used by the pipeline.
    """

    team: str
    type: EventType
    subtype: str | None
    period: int
    start_frame: int
    start_time: float
    end_frame: int | None
    end_time: float | None
    from_player: str | None
    to_player: str | None
    start_x: float
    start_y: float
    end_x: float
    end_y: float


@dataclass(frozen=True)
class Match:
    """One match: per-period tracking plus its event feed.

    For each period, ``tracking[p]`` has arrays shaped:
        timestamps    (T,)             seconds on the match clock (does not reset at half-time)
        ball          (T, 2)           x, y metres; NaN when not tracked
        home_players  (T, n_home, 2)   x, y metres; NaN when the player is not on the pitch
        away_players  (T, n_away, 2)
    ``frames[p]`` gives the frame number of each row, which events' start_frame and
    end_frame refer to. Player axis order follows ``home_player_ids`` /
    ``away_player_ids``, the ids used by the events' from_player/to_player.
    """

    match_id: str
    home_player_ids: tuple[str, ...]
    away_player_ids: tuple[str, ...]
    tracking: dict[int, TrackingSequence]
    frames: dict[int, NDArray[np.int64]]
    events: tuple[MatchEvent, ...]
