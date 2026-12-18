"""Draw the animated State vs. Path figure at the top of the README.

    uv run python scripts/readme_hero.py    # assets/state-vs-path.svg and state-vs-path-still.svg

One possession of an IDSSE match, searched twice with ball + team shape: by its path (the whole
5 s aligned with DTW, ``experiments/e1/configs/ball_team_shape.json``) and by its state (the last
frame, ``experiments/e2/configs/last_1frame/ball_team_shape.json``). Each search ranks every
situation of the other matches, as ``svp evaluate`` does, and its 20 nearest show their own 5 s,
then whether their ball went on to reach the final third. The SVG moves with CSS keyframes, which
GitHub plays in an image. Every element's plain style is how it looks when the story is over, so
the still version, for readers who prefer reduced motion, is the same figure without the
keyframes.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import (
    DistanceSpec,
    distance_from_spec,
    spec_from_mapping,
    spec_with,
)
from precedent_search import PREFIX_FRAMES, LiveMatch
from prepared_corpus import PreparedCorpus, PreparedMatch
from situation_corpus import EvaluationCorpus, load_corpus
from soccer_situation_domain import (
    FINAL_THIRD_X_M,
    FRAME_RATE_HZ,
    FRAME_SECONDS,
    GOAL_WIDTH_M,
    HOME,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PREFIX_SECONDS,
    Situation,
    TrackingSequence,
    mirrored,
    situation_key,
)

Points = NDArray[np.float64]  # (..., 2): x and y

# The possession: its match, period and first frame in the period.
MATCH, PERIOD, START_ROW = "DFL-MAT-J03WOH", 2, 58282
DATASETS = ("metrica", "idsse", "pff")  # the evaluated corpus (D57)
PATH_CONFIG = Path("experiments/e1/configs/ball_team_shape.json")
STATE_CONFIG = Path("experiments/e2/configs/last_1frame/ball_team_shape.json")
K = 20  # the evaluation's primary k (D6)
CREDIT = "Tracking data: Metrica, IDSSE, PFF FC"
MIRROR_TOLERANCE = 1e-9  # two ways of computing one distance may differ by rounding
# How much of a future is drawn if its ball never reaches the final third.
LONGEST_FUTURE_SECONDS = 6.0

# The story, in seconds of animation.
FREEZE = 4.2  # the query's 5 s have played, and the clock stops
ASK = 4.5
PASTS = 5.0  # the precedents' own 5 s flow in
MEET = 7.0  # and reach the moment that matched
FUTURES = 7.6  # what came after each of them
REVEAL = 11.4  # what came after the query
LOOP_END = 20.5  # everything fades, and the loop starts again
LOOP = 21.0
FUTURES_SPEED = 2.0  # seconds of play per second of animation
REVEAL_SPEED = 2.0
QUESTION_SECONDS = 1.5  # the shortest time "And this one?" is shown
INSTANT = 0.01  # two keyframes at the same time would cancel each other
PLAY_STOPS = 16  # how many positions the 5 s of play are cut to; the browser glides between them
MIN_STEP_M = 0.2  # the ball has to move this far for a new point of its path

# The canvas: a header with the story, then the two pitches side by side, each with its label.
WIDTH = 1000
GUTTER = 16
HEADER = 84
PANEL_WIDTH = (WIDTH - 3 * GUTTER) / 2
VIEW_LENGTH_M, VIEW_WIDTH_M = PITCH_LENGTH_M + 5, PITCH_WIDTH_M + 4  # the pitch and a border
SCALE = PANEL_WIDTH / VIEW_LENGTH_M  # pixels per metre
PANEL_HEIGHT = VIEW_WIDTH_M * SCALE
LABEL = 88
HEIGHT = round(HEADER + PANEL_HEIGHT + LABEL)
PANEL_LEFTS = (GUTTER, 2 * GUTTER + PANEL_WIDTH)

# Markings in metres, a box as its depth and width (the Laws of the Game, Law 1).
CIRCLE_RADIUS_M = 9.15
PENALTY_SPOT_M = 11.0
PENALTY_AREA_M, GOAL_AREA_M = (16.5, 40.32), (5.5, 18.32)
GOAL_M = (-2.0, GOAL_WIDTH_M)  # behind the goal line; the Laws set no depth
STRIPES = 9

STYLE = """
.marks{fill:none;stroke:#fff;stroke-opacity:.22;stroke-width:1.4}
.stripes{fill:#fff;fill-opacity:.022}
.third{fill:#ff8a3d;fill-opacity:.09}
.third-line{stroke:#ff8a3d;stroke-opacity:.55;stroke-width:1.4;stroke-dasharray:4 4}
.paths{fill:none;stroke-linecap:round;stroke-linejoin:round}
.past{stroke:#9cc4b1;stroke-width:1.3;opacity:.5}
.future{stroke:#d5e8de;stroke-width:1.3;opacity:.4}
.reached{stroke:#ff8a3d;stroke-width:2}
.query{stroke:#fff;stroke-width:3}
.entry{fill:#ff8a3d;stroke:#0d1f16;stroke-width:1.2}
.this-entry{fill:#ff8a3d;stroke:#fff;stroke-width:2.4}
.matched{fill:#d5e8de;stroke:#0d1f16;stroke-width:.8}
.ring{fill:none;stroke:#fff;stroke-width:2.4}
.ball,.reveal{fill:#fff}
.attacker{fill:#e9f4ee;fill-opacity:.6}
.defender{fill:none;stroke:#e9f4ee;stroke-opacity:.55;stroke-width:1.4}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#f2f7f4}
.caption{font-size:27px;font-weight:700;letter-spacing:-.3px}
.clock{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.name{font-size:22px;font-weight:800;letter-spacing:1.5px}
.how{font-size:15px;fill:#b9cdc3}
.count{font-size:18px;font-weight:700}
.credit{font-size:12px;fill:#b9cdc3;fill-opacity:.7}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
"""


@dataclass(frozen=True)
class Precedents:
    """One search's precedents: each one's ball in its own 5 s, and after them."""

    pasts: Sequence[Points]
    futures: Sequence[Points]  # to the final third, or LONGEST_FUTURE_SECONDS if it never got there
    reached: Sequence[bool]  # whether the ball reached the final third before the possession ended


@dataclass(frozen=True)
class Moment:
    """A query and its precedents under both searches, with the attack towards +x."""

    ball: Points  # (frames, 2)
    attackers: Points  # (frames, players, 2)
    defenders: Points
    what_happened: Points  # the query's ball from the end of its 5 s to the final third
    path: Precedents
    state: Precedents
    other_matches: int

    @property
    def seconds_to_entry(self) -> float:
        """From the end of the query's 5 s to its ball entering the final third."""

        return (len(self.what_happened) - 1) * FRAME_SECONDS

    @property
    def now_seconds(self) -> float:
        """The match clock in the period when the query's 5 s end."""

        return (START_ROW + PREFIX_FRAMES - 1) * FRAME_SECONDS


def until_final_third(ball: Points) -> tuple[Points, bool]:
    """``ball`` up to the frame it enters the final third, and whether it does."""

    inside = np.flatnonzero(ball[:, 0] >= FINAL_THIRD_X_M)
    if inside.size:
        return ball[: inside[0] + 1], True

    return ball[: round(LONGEST_FUTURE_SECONDS * FRAME_RATE_HZ) + 1], False


def ball_after(past: TrackingSequence, future: TrackingSequence) -> Points:
    """The ball from the last frame of ``past`` through ``future``."""

    return np.vstack([past.ball[-1:, :2], future.ball[:, :2]])


def read_config(path: Path) -> DistanceSpec:
    return spec_from_mapping(json.loads(path.read_text(encoding="utf-8")))


def precedents(
    corpus: EvaluationCorpus,
    query: Situation,
    spec: DistanceSpec,
    matches: dict[str, PreparedMatch],
) -> Precedents:
    """The ``K`` situations of other matches nearest to ``query`` under ``spec``, each drawn
    mirrored where its mirror image is the one that matched (D29)."""

    candidates = [situation for situation in corpus.situations if situation.match_id != MATCH]
    distances = distance_from_spec(spec, corpus.teams).distances_to(query, candidates)
    nearest = np.argsort(distances, kind="stable")[:K]
    unmirrored = distance_from_spec(spec_with(spec, mirror_invariant=False), corpus.teams)

    pasts, futures, reached = [], [], []
    for index in nearest:
        precedent = candidates[index]
        key = situation_key(precedent)
        live = LiveMatch(matches[precedent.match_id].load())
        window = live.window(precedent.period, corpus.start_rows[key], PREFIX_FRAMES)
        past, future = window.situation.tracking, window.continuation

        if unmirrored(query, precedent) > distances[index] + MIRROR_TOLERANCE:
            past, future = mirrored(past), mirrored(future)

        drawn, _ = until_final_third(ball_after(past, future))
        pasts.append(past.ball[:, :2])
        futures.append(drawn)
        reached.append(bool(corpus.outcomes[key].reaches_final_third))

    return Precedents(pasts=pasts, futures=futures, reached=reached)


def find_moment(corpus_dir: Path) -> Moment:
    """Search the prepared corpus with the 5 s situation that starts at ``START_ROW``."""

    store = PreparedCorpus(corpus_dir)
    matches = {stored.match_id: stored for stored in store.matches()}
    corpus = load_corpus(store, DATASETS)
    query = next(
        situation
        for situation in corpus.situations
        if situation.match_id == MATCH
        and situation.period == PERIOD
        and corpus.start_rows[situation_key(situation)] == START_ROW
    )

    path = precedents(corpus, query, read_config(PATH_CONFIG), matches)
    state = precedents(corpus, query, read_config(STATE_CONFIG), matches)

    window = LiveMatch(matches[MATCH].load()).window(PERIOD, START_ROW, PREFIX_FRAMES)
    tracking = window.situation.tracking
    what_happened, reached = until_final_third(ball_after(tracking, window.continuation))
    if not reached:
        raise SystemExit("the figure says this ball reached the final third, and it did not")

    teams = (tracking.home_players, tracking.away_players)
    in_possession = corpus.teams[situation_key(query)]
    attackers, defenders = teams if in_possession == HOME else reversed(teams)

    return Moment(
        ball=tracking.ball[:, :2],
        attackers=attackers,
        defenders=defenders,
        what_happened=what_happened,
        path=path,
        state=state,
        other_matches=len(corpus.matches) - 1,
    )


def at(seconds: float) -> str:
    """A time in the loop, as a keyframe percentage."""

    return f"{100 * seconds / LOOP:.2f}%"


def play_stops(per_frame: NDArray[np.float64]) -> zip[tuple[float, NDArray[np.float64]]]:
    """``(time, value)`` at ``PLAY_STOPS`` moments while the query's 5 s play, from one value per
    frame."""

    frames = np.linspace(0, len(per_frame) - 1, PLAY_STOPS).round().astype(int)
    return zip(FREEZE * frames / (len(per_frame) - 1), per_frame[frames], strict=True)


class Timeline:
    """CSS classes that animate elements on one looping clock, or only style them if still."""

    def __init__(self, still: bool) -> None:
        self.still = still
        self.rules: dict[str, str] = {}

    def _rule(self, name: str, keyframes: str, plain_style: str = "") -> str:
        if self.still:
            self.rules[name] = f".{name}{{{plain_style}}}\n" if plain_style else ""
        else:
            self.rules[name] = (
                f"@keyframes {name}{{{keyframes}}}"
                f".{name}{{{plain_style}animation:{name} {LOOP:g}s linear infinite}}\n"
            )

        return name

    def appear(self, start: float, fade: float = 0.25) -> str:
        """Shown from ``start`` to the end of the loop, and in the finished figure."""

        hidden, shown = f"0%,{at(start)}{{opacity:0}}", f"{at(start + fade)},{at(LOOP_END)}"
        return self._rule(
            f"from{1000 * start:.0f}in{1000 * fade:.0f}",
            f"{hidden}{shown}{{opacity:1}}to{{opacity:0}}",
        )

    def between(self, start: float, end: float, fade: float = 0.2) -> str:
        """Shown from ``start`` to ``end`` only, and not in the finished figure."""

        shown = f"{at(start + fade)},{at(end - fade)}{{opacity:1}}"
        return self._rule(
            f"from{1000 * start:.0f}to{1000 * end:.0f}in{1000 * fade:.0f}",
            f"0%,{at(start)}{{opacity:0}}{shown}{at(end)},to{{opacity:0}}",
            plain_style="opacity:0;",
        )

    def until_replaced(self, start: float, end: float) -> str:
        """Shown from ``start`` until an element that ``appear``s at ``end`` takes its place."""

        return self.between(start, end + INSTANT, INSTANT)

    def travel(self, name: str, path: Points) -> str:
        """Moves an element that is drawn at the end of ``path`` along it, while the 5 s play."""

        steps = [
            f"{at(time)}{{transform:translate({x:.1f}px,{y:.1f}px)}}"
            for time, (x, y) in play_stops(path - path[-1])
        ]
        return self._rule(name, f"{''.join(steps)}to{{transform:none}}")

    def trace(self, name: str, path: Points) -> str:
        """Draws ``path`` behind an element that ``travel``s along it."""

        covered = np.concatenate([[0], np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()])
        steps = [
            f"{at(time)}{{stroke-dashoffset:{left:.1f}}}"
            for time, left in play_stops(covered[-1] - covered)
        ]
        dashes = f"stroke-dasharray:{covered[-1]:.1f};"
        return self._rule(name, f"{''.join(steps)}to{{stroke-dashoffset:0}}", plain_style=dashes)


def to_pixels(points: Points) -> Points:
    """Centre-origin pitch metres to pixels of a panel."""

    x = (points[..., 0] + VIEW_LENGTH_M / 2) * SCALE
    y = (VIEW_WIDTH_M / 2 - points[..., 1]) * SCALE
    return np.stack([x, y], axis=-1)


def pixel(x: float, y: float) -> str:
    """One point of the pitch, as SVG path coordinates."""

    across, down = to_pixels(np.array([x, y]))
    return f"{across:.1f} {down:.1f}"


def rectangle(x1: float, x2: float, width: float) -> str:
    """The SVG path of a rectangle of the pitch, centred on its long axis."""

    top, bottom = width / 2, -width / 2
    return f"M{pixel(x1, top)}L{pixel(x2, top)}L{pixel(x2, bottom)}L{pixel(x1, bottom)}Z"


def path_data(points: Points) -> str:
    """The SVG path through ``points``, broken where the ball is not tracked."""

    commands, pen, last = [], "M", np.full(2, np.inf)
    for point in points:
        if np.isnan(point).any():
            pen = "M"
        elif pen == "M" or np.linalg.norm(point - last) >= MIN_STEP_M:
            commands.append(f"{pen}{pixel(*point)}")
            pen, last = "L", point

    return "".join(commands)


def circle(point: Points, radius: float, classes: str) -> str:
    """A circle at a point of the pitch."""

    across, down = to_pixels(point)
    return f'<circle class="{classes}" cx="{across:.1f}" cy="{down:.1f}" r="{radius}"/>'


def text(x: float, y: float, classes: str, words: str, anchor: str = "start") -> str:
    return f'<text class="{classes}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{words}</text>'


def last_tracked(points: Points) -> Points:
    """The last point of ``points`` where the ball is tracked."""

    tracked = points[~np.isnan(points).any(axis=1)]
    return np.asarray(tracked[-1], dtype=np.float64)


def unfolding(
    timeline: Timeline, paths: Sequence[Points], start: float, speed: float, frames_per_step: int
) -> str:
    """Several ball paths at once, each growing at ``speed`` times the pace of play."""

    if not paths:
        return ""

    longest = max(len(path) for path in paths)
    steps = []
    for first in range(0, longest - 1, frames_per_step):
        pieces = [path_data(path[first : first + frames_per_step + 1]) for path in paths]
        shown = timeline.appear(start + first * FRAME_SECONDS / speed)
        steps.append(f'<path class="{shown}" d="{"".join(pieces)}"/>')

    return "\n".join(steps)


def goal_end(side: int) -> str:
    """The boxes, the goal and the penalty arc at one end: ``side`` is -1 for the left, 1 for the
    right."""

    goal_line = side * PITCH_LENGTH_M / 2
    boxes = [
        rectangle(goal_line, goal_line - side * depth, width)
        for depth, width in (PENALTY_AREA_M, GOAL_AREA_M, GOAL_M)
    ]

    # The arc is the part of a circle around the penalty spot that is outside the penalty area.
    penalty_area_depth, _ = PENALTY_AREA_M
    edge = goal_line - side * penalty_area_depth
    half_arc = float(np.sqrt(CIRCLE_RADIUS_M**2 - (penalty_area_depth - PENALTY_SPOT_M) ** 2))
    radius, sweep = CIRCLE_RADIUS_M * SCALE, int(side < 0)
    ends = pixel(edge, half_arc), pixel(edge, -half_arc)
    arc = f"M{ends[0]}A{radius:.1f} {radius:.1f} 0 0 {sweep} {ends[1]}"

    return "".join([*boxes, arc])


def pitch() -> str:
    """The turf, its mowing stripes, the markings and the final third the attack is heading for."""

    left, _ = to_pixels(np.array([-PITCH_LENGTH_M / 2, 0]))
    stripe = PITCH_LENGTH_M * SCALE / (2 * STRIPES)
    stripes = [
        f'<rect x="{left + 2 * i * stripe:.1f}" width="{stripe:.1f}" height="{PANEL_HEIGHT:.1f}"/>'
        for i in range(STRIPES)
    ]

    half_length, half_width = PITCH_LENGTH_M / 2, PITCH_WIDTH_M / 2
    outline = rectangle(-half_length, half_length, PITCH_WIDTH_M)
    halfway = f"M{pixel(0, half_width)}L{pixel(0, -half_width)}"
    centre_circle = circle(np.zeros(2), CIRCLE_RADIUS_M * SCALE, "centre")
    third = rectangle(FINAL_THIRD_X_M, half_length, PITCH_WIDTH_M)
    third_line = f"M{pixel(FINAL_THIRD_X_M, half_width)}L{pixel(FINAL_THIRD_X_M, -half_width)}"

    return (
        f'<rect width="{PANEL_WIDTH:.1f}" height="{PANEL_HEIGHT:.1f}" rx="12" fill="url(#turf)"/>\n'
        f'<g class="stripes">{"".join(stripes)}</g>\n'
        f'<path class="third" d="{third}"/><path class="third-line" d="{third_line}"/>\n'
        f'<g class="marks"><path d="{outline}{halfway}{goal_end(-1)}{goal_end(1)}"/>'
        f"{centre_circle}</g>"
    )


def players(timeline: Timeline, moment: Moment, panel: int) -> str:
    """Both teams where they are when the clock stops, after playing the 5 s."""

    drawn = []
    for role, team in (("attacker", moment.attackers), ("defender", moment.defenders)):
        for slot, track in enumerate(np.moveaxis(team, 1, 0)):
            if not np.isnan(track).any():
                moves = timeline.travel(f"{role}{slot}p{panel}", to_pixels(track))
                drawn.append(circle(track[-1], 3.6, f"{role} {moves}"))

    return f'<g class="{timeline.appear(0)}">{"".join(drawn)}</g>'


def future_speed(future: Points) -> float:
    """How fast a precedent's future is played: ``FUTURES_SPEED``, or faster for one whose ball
    takes longer than ``LONGEST_FUTURE_SECONDS`` to reach the final third, so it gets there as
    the others stop."""

    seconds = (len(future) - 1) * FRAME_SECONDS
    return max(FUTURES_SPEED, seconds * FUTURES_SPEED / LONGEST_FUTURE_SECONDS)


def entry_time(future: Points) -> float:
    """When a precedent's ball enters the final third, in seconds of animation."""

    return FUTURES + (len(future) - 1) * FRAME_SECONDS / future_speed(future)


def reaching(found: Precedents) -> list[Points]:
    """The futures of the precedents whose ball reached the final third."""

    return [future for future, reached in zip(found.futures, found.reached, strict=True) if reached]


def precedent_paths(timeline: Timeline, found: Precedents) -> str:
    """Every precedent's ball, before and after the moment that matched."""

    past_speed = PREFIX_SECONDS / (MEET - PASTS)
    pasts = unfolding(timeline, found.pasts, PASTS, past_speed, frames_per_step=10)
    matched = "".join(circle(last_tracked(past), 2.4, "matched") for past in found.pasts)

    futures = zip(found.futures, found.reached, strict=True)
    elsewhere = [future for future, reached in futures if not reached]
    others = unfolding(timeline, elsewhere, FUTURES, FUTURES_SPEED, frames_per_step=10)
    entering = [
        unfolding(timeline, [future], FUTURES, future_speed(future), frames_per_step=5)
        for future in reaching(found)
    ]
    entries = [
        circle(last_tracked(future), 4.2, timeline.appear(entry_time(future), fade=0.12))
        for future in reaching(found)
    ]

    return (
        f'<g class="paths past">{pasts}</g>\n'
        f'<g class="paths future">{others}</g>\n'
        f'<g class="paths reached">{"".join(entering)}</g>\n'
        f'<g class="{timeline.appear(MEET)}">{matched}</g>\n'
        f'<g class="entry">{"".join(entries)}</g>'
    )


def reveal_time(seconds: float) -> float:
    """When what happened ``seconds`` after the query is shown, in seconds of animation."""

    return REVEAL + seconds / REVEAL_SPEED


def query_ball(timeline: Timeline, moment: Moment, panel: int) -> str:
    """The query's ball: its 5 s as a line, then what happened as a dot every 0.16 s."""

    shown, now, played = timeline.appear(0), moment.ball[-1], to_pixels(moment.ball)
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in played)
    line = f'<polyline class="paths query {timeline.trace(f"trail{panel}", played)}" points="{points}"/>'
    ball = circle(now, 3.8, f"ball {timeline.travel(f'ball{panel}', played)}")
    ring = circle(now, 8, f"ring {timeline.appear(FREEZE, fade=0.1)}")

    happened, frames_per_dot = moment.what_happened, round(0.16 / FRAME_SECONDS)
    dots = [
        circle(happened[frame], 1.9, timeline.appear(reveal_time(frame * FRAME_SECONDS), fade=0.1))
        for frame in range(frames_per_dot, len(happened), frames_per_dot)
    ]
    entered = timeline.appear(reveal_time(moment.seconds_to_entry))
    entry = circle(happened[-1], 5.5, f"this-entry {entered}")

    return (
        f'<g class="{shown}">{line}</g>\n<g class="reveal">{"".join(dots)}</g>\n'
        f'{ring}<g class="{shown}">{ball}</g>{entry}'
    )


def clock_label(second: int) -> str:
    return f"{second // 60}:{second % 60:02d}"


def clock(timeline: Timeline, moment: Moment) -> str:
    """The match clock: it runs, stops while the corpus is searched, and runs on."""

    now, played, to_entry = (
        int(moment.now_seconds),
        round(PREFIX_SECONDS),
        round(moment.seconds_to_entry),
    )
    ticks = [(now - played + second, second * FREEZE / played) for second in range(played + 1)]
    ticks += [(now + second, reveal_time(second)) for second in range(1, to_entry + 1)]

    x = WIDTH - GUTTER - 4
    running = [
        text(x, 52, f"clock {timeline.until_replaced(start, end)}", clock_label(second), "end")
        for (second, start), (_, end) in pairwise(ticks)
    ]
    last, stops = ticks[-1]
    stopped = text(x, 52, f"clock {timeline.appear(stops, INSTANT)}", clock_label(last), "end")

    return "".join([*running, stopped])


def captions(timeline: Timeline, moment: Moment) -> str:
    """The line at the top that tells the story."""

    # The question stays up long enough to be read, however soon the ball gets there.
    finished = max(reveal_time(moment.seconds_to_entry), REVEAL + QUESTION_SECONDS)
    lines = [
        (0, FREEZE + 0.2, "Five seconds into a possession."),
        (ASK, MEET, f"Search {moment.other_matches} other matches: the {K} most similar moments."),
        (MEET, REVEAL, "Did their ball reach the final third?"),
        (REVEAL, finished, "And this one?"),
    ]
    shown = [
        text(GUTTER + 4, 52, f"caption {timeline.between(start, end)}", words)
        for start, end, words in lines
    ]
    answer = f"caption {timeline.appear(finished)}"
    state, path = sum(moment.state.reached), sum(moment.path.reached)
    verdict = f"It did, like {state} of the state's {K}. The path's: {path}."
    shown.append(text(GUTTER + 4, 52, answer, verdict))

    return "\n".join(shown)


def label(timeline: Timeline, found: Precedents, name: str, how: str, left: float) -> str:
    """Under a pitch: which search it is, and a count that goes up with each entry."""

    top = HEADER + PANEL_HEIGHT
    heading = [
        text(left + 4, top + 28, "name", name),
        text(left + 4 + 14 * len(name) + 18, top + 28, "how", how),
    ]

    # The count so far after each entry, once per tenth of a second: entries at the same moment
    # go up together.
    entries = sorted(entry_time(future) for future in reaching(found))
    so_far = {round(FUTURES, 1): 0} | {
        round(time, 1): count for count, time in enumerate(entries, start=1)
    }
    times = list(so_far)
    classes = [timeline.until_replaced(start, end) for start, end in pairwise(times)]
    classes.append(timeline.appear(times[-1], INSTANT))
    total = len(found.reached)
    counts = [
        text(left + 24, top + 60, f"count {shown}", f"{count} of {total} reached it")
        for count, shown in zip(so_far.values(), classes, strict=True)
    ]

    key = f'cx="{left + 10:.1f}" cy="{top + 54}" r="6.5"'
    dot = f'<circle class="entry {timeline.appear(times[0], INSTANT)}" {key}/>'

    return "\n".join([*heading, dot, *counts])


def panel(timeline: Timeline, moment: Moment, found: Precedents, index: int) -> str:
    """One pitch: the query, and one search's precedents."""

    layers = [
        pitch(),
        players(timeline, moment, index),
        f'<g class="{timeline.appear(ASK)}">{precedent_paths(timeline, found)}</g>',
        query_ball(timeline, moment, index),
    ]
    left = PANEL_LEFTS[index]
    return f'<g transform="translate({left:.1f} {HEADER})">\n{"\n".join(layers)}\n</g>'


def hero_svg(moment: Moment, still: bool) -> str:
    """The whole figure: animated, or as it looks when the story is over."""

    timeline = Timeline(still)
    path_left, state_left = PANEL_LEFTS
    named = timeline.appear(ASK)
    layers = [
        panel(timeline, moment, moment.path, 0),
        panel(timeline, moment, moment.state, 1),
        f'<g class="{named}">',
        label(timeline, moment.path, "PATH", "ball + team shape, the whole 5 s (DTW)", path_left),
        label(timeline, moment.state, "STATE", "ball + team shape, the last frame", state_left),
        "</g>",
        clock(timeline, moment),
        captions(timeline, moment),
        text(WIDTH - GUTTER - 4, HEIGHT - 8, "credit", CREDIT, "end"),
    ]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">
<title>One moment of a match, searched by its path and by its state</title>
<defs>
<linearGradient id="turf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#153a28"/><stop offset="1" stop-color="#0c1f16"/></linearGradient>
<clipPath id="card"><rect width="{WIDTH}" height="{HEIGHT}" rx="18"/></clipPath>
</defs>
<style>{STYLE}{"".join(timeline.rules.values())}</style>
<g clip-path="url(#card)">
<rect width="{WIDTH}" height="{HEIGHT}" fill="#0b1a12"/>
{"\n".join(layers)}
</g>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README's State vs. Path animation.")
    parser.add_argument("--corpus", type=Path, default=Path("outputs/corpus"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    moment = find_moment(args.corpus)
    for name, still in (("state-vs-path.svg", False), ("state-vs-path-still.svg", True)):
        (args.out_dir / name).write_text(hero_svg(moment, still), encoding="utf-8")

    for name, found in (("path", moment.path), ("state", moment.state)):
        print(f"{name}: {sum(found.reached)} of {len(found.reached)} reached the final third")
    print(f"drawn in {args.out_dir}")


if __name__ == "__main__":
    main()
