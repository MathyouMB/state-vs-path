"""Draw the animated moment at the top of the README.

    uv run python scripts/readme_moment.py    # assets/moment.svg and assets/moment-still.svg

One possession of Metrica's first sample game, the situations nearest to it under ``end_state``,
and what came after each of them. It is the answer of ``stratalign search --match Sample_Game_1
--at 6:19.1``, from the same search (D21). The SVG moves with CSS keyframes, which GitHub plays in
an image. Every element's plain style is how it looks when the story is over, so the still version,
for readers who prefer reduced motion, is the same figure without the keyframes.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import EndStateDistance
from precedent_search import LiveMatch, LiveQuery, MethodSearch, PrecedentSearch
from prepared_corpus import PreparedCorpus, PreparedMatch
from soccer_situation_domain import (
    FRAME_RATE_HZ,
    FRAME_SECONDS,
    GOAL_WIDTH_M,
    HOME,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PREFIX_SECONDS,
    PossessionEnd,
    TrackingSequence,
    mirrored,
    situation_key,
)

Points = NDArray[np.float64]  # (..., 2): x and y

MATCH, PERIOD, NOW_SECONDS = "Sample_Game_1", 1, 6 * 60 + 19.1
CREDIT = "Tracking data: Metrica, IDSSE, PFF FC, SoccerTrack v2"
OPENING_LINE = "The home side wins the ball."  # what happens in that possession's 5 s
METHOD = "end_state"
MIRROR_TOLERANCE = 1e-9  # two ways of computing one distance may differ by rounding
# How much of a future is drawn if it does not end in a shot. One that does is drawn to the shot.
LONGEST_FUTURE_SECONDS = 8.0

# The story, in seconds of animation.
FREEZE = 4.2  # the query's 5 s have played, and the clock stops
ASK = 4.4
PASTS = 6.3  # the precedents' own 5 s flow in
MEET = 8.2  # and reach the moment that matched
FUTURES = 8.7  # what came after each of them
REVEAL = 13.6  # what came after the query
LOOP_END = 21.5  # everything fades, and the loop starts again
LOOP = 22.0
FUTURES_SPEED = 2.0  # seconds of play per second of animation
REVEAL_SPEED = 3.0
INSTANT = 0.01  # two keyframes at the same time would cancel each other
PLAY_STOPS = 16  # how many positions the 5 s of play are cut to; the browser glides between them

WIDTH = 1000
SCALE = 9.0  # pixels per metre
MARGIN = (WIDTH - PITCH_LENGTH_M * SCALE) / 2
TOP_Y_M, BOTTOM_Y_M = 36.6, -23.8  # the part of the pitch shown
HEIGHT = round((TOP_Y_M - BOTTOM_Y_M) * SCALE)
TEXT_X = MARGIN + 24
CAPTION_Y = HEIGHT - 56
MIN_STEP_M = 0.2  # the ball has to move this far for a new point of its path

# Markings in metres, a box as its depth and width (the Laws of the Game, Law 1).
CIRCLE_RADIUS_M = 9.15
PENALTY_SPOT_M = 11.0
PENALTY_AREA_M, GOAL_AREA_M = (16.5, 40.32), (5.5, 18.32)
GOAL_M = (-2.0, GOAL_WIDTH_M)  # behind the goal line; the Laws set no depth
STRIPES = 9

STYLE = """
.marks{fill:none;stroke:#fff;stroke-opacity:.2;stroke-width:2}
.stripes{fill:#fff;fill-opacity:.022}
.paths{fill:none;stroke-linecap:round;stroke-linejoin:round}
.past{stroke:#9cc4b1;stroke-width:1.8;opacity:.42}
.future{stroke:#d5e8de;stroke-width:1.8;opacity:.5}
.shot{stroke:#ff8a3d;stroke-width:3}
.query{stroke:#fff;stroke-width:4.5}
.shot-taken{fill:#ff8a3d;stroke:#0d1f16;stroke-width:2}
.this-shot{fill:#ff8a3d;stroke:#fff;stroke-width:3}
.matched{fill:#d5e8de;stroke:#0d1f16;stroke-width:1}
.ring{fill:#0d1f16;stroke:#fff;stroke-width:3.5}
.ball,.reveal{fill:#fff}
.attacker{fill:#e9f4ee;fill-opacity:.6}
.defender{fill:none;stroke:#e9f4ee;stroke-opacity:.55;stroke-width:2}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#f2f7f4}
.caption{font-size:34px;font-weight:700;letter-spacing:-.4px}
.note{font-size:19px;fill:#b9cdc3}
.note tspan{font-weight:600;fill:#f2f7f4}
.time{font-size:17px;font-weight:600;paint-order:stroke;stroke:#12291d;stroke-width:6px;stroke-linejoin:round}
.clock{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.credit{font-size:13px;fill:#b9cdc3;fill-opacity:.75}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
"""


@dataclass(frozen=True)
class Moment:
    """A query, its precedents and what came after them, with the attack towards +x."""

    ball: Points  # (frames, 2)
    attackers: Points  # (frames, players, 2)
    defenders: Points
    what_happened: Points  # the query's ball from the end of its 5 s to the end of its possession
    pasts: Sequence[Points]  # each precedent's ball in its own 5 s
    futures: Sequence[Points]  # and after them, starting where its past ends
    shots: Sequence[bool]  # whether each precedent's possession ended in a shot
    other_matches: int
    shot_base_rate: float

    @property
    def seconds_to_shot(self) -> float:
        """From the end of the query's 5 s to its own shot."""

        return (len(self.what_happened) - 1) * FRAME_SECONDS


def ball_after(past: TrackingSequence, future: TrackingSequence) -> Points:
    """The ball from the last frame of ``past`` through ``future``."""

    return np.vstack([past.ball[-1:, :2], future.ball[:, :2]])


def precedent_balls(
    search: PrecedentSearch,
    query: LiveQuery,
    result: MethodSearch,
    matches: Mapping[str, PreparedMatch],
) -> Iterator[tuple[Points, Points]]:
    """Each precedent's ball in its own 5 s, and from there to the end of its possession. One whose
    mirror image is the match is drawn mirrored (D29)."""

    teams = {**search.corpus.teams, situation_key(query.situation): query.team}
    unmirrored_distance = EndStateDistance(teams, mirror_invariant=False)

    for precedent in result.precedents:
        match_id, _ = precedent.key
        live = LiveMatch(matches[match_id].load())
        window = live.window(precedent.period, precedent.start_row, query.frames)
        past, future = window.situation.tracking, window.continuation

        distance = unmirrored_distance(query.situation, search.situation(precedent.key))
        if distance > precedent.distance + MIRROR_TOLERANCE:
            past, future = mirrored(past), mirrored(future)

        yield past.ball[:, :2], ball_after(past, future)


def find_moment(corpus_dir: Path) -> Moment:
    """Search the prepared corpus with the possession in progress at ``NOW_SECONDS``."""

    store = PreparedCorpus(corpus_dir)
    matches = {stored.match_id: stored for stored in store.matches()}
    live = LiveMatch(matches[MATCH].load())
    query = live.query_at(PERIOD, round(NOW_SECONDS / FRAME_SECONDS))
    if not isinstance(query, LiveQuery):
        raise SystemExit(f"nothing to search: {query.reason}")

    search = PrecedentSearch.load(store, methods=[METHOD])
    outcome = search.outcome(query.corpus_key)
    if outcome is None or outcome.possession_end is not PossessionEnd.SHOT:
        raise SystemExit("the figure says this possession ended in a shot, and it did not")

    result = search.search(query)[0]
    pasts, futures = zip(*precedent_balls(search, query, result, matches), strict=True)
    endings = [precedent.outcome.possession_end for precedent in result.precedents]
    forecast = next(found for found in result.forecasts if found.target == "possession_end")

    window = live.window(PERIOD, query.start_row, query.frames)
    tracking = window.situation.tracking
    teams = (tracking.home_players, tracking.away_players)
    attackers, defenders = teams if query.team == HOME else reversed(teams)

    return Moment(
        ball=tracking.ball[:, :2],
        attackers=attackers,
        defenders=defenders,
        what_happened=ball_after(tracking, window.continuation),
        pasts=pasts,
        futures=futures,
        shots=[ending is PossessionEnd.SHOT for ending in endings],
        other_matches=len(search.corpus.matches) - 1,
        shot_base_rate=forecast.base_rate[forecast.classes.index(PossessionEnd.SHOT.value)],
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
    """Centre-origin pitch metres to SVG pixels."""

    x = MARGIN + (points[..., 0] + PITCH_LENGTH_M / 2) * SCALE
    y = (TOP_Y_M - points[..., 1]) * SCALE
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


def unfolding(
    timeline: Timeline, paths: Sequence[Points], start: float, speed: float, frames_per_step: int
) -> str:
    """Several ball paths at once, each growing at ``speed`` times the pace of play."""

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
    """The turf, its mowing stripes and the markings."""

    stripe = PITCH_LENGTH_M * SCALE / (2 * STRIPES)
    stripes = [
        f'<rect x="{MARGIN + 2 * i * stripe:.1f}" width="{stripe:.1f}" height="{HEIGHT}"/>'
        for i in range(STRIPES)
    ]

    half_length, half_width = PITCH_LENGTH_M / 2, PITCH_WIDTH_M / 2
    outline = rectangle(-half_length, half_length, PITCH_WIDTH_M)
    halfway = f"M{pixel(0, half_width)}L{pixel(0, -half_width)}"
    centre_circle = circle(np.zeros(2), CIRCLE_RADIUS_M * SCALE, "centre")

    return (
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#turf)"/>\n'
        f'<g class="stripes">{"".join(stripes)}</g>\n'
        f'<g class="marks"><path d="{outline}{halfway}{goal_end(-1)}{goal_end(1)}"/>'
        f"{centre_circle}</g>"
    )


def players(timeline: Timeline, moment: Moment) -> str:
    """Both teams where they are when the clock stops, after playing the 5 s."""

    drawn = []
    for role, team in (("attacker", moment.attackers), ("defender", moment.defenders)):
        for slot, track in enumerate(np.moveaxis(team, 1, 0)):
            if not np.isnan(track).any():
                moves = timeline.travel(f"{role}{slot}", to_pixels(track))
                drawn.append(circle(track[-1], 5.5, f"{role} {moves}"))

    return f'<g class="{timeline.appear(0)}">{"".join(drawn)}</g>'


def shot_times(moment: Moment) -> list[float]:
    """When each precedent's shot is taken, in seconds of animation."""

    scored = zip(moment.futures, moment.shots, strict=True)
    frames = [len(future) - 1 for future, shot in scored if shot]
    return [FUTURES + count * FRAME_SECONDS / FUTURES_SPEED for count in frames]


def precedents(timeline: Timeline, moment: Moment) -> str:
    """Every precedent's ball, before and after the moment that matched."""

    past_speed = PREFIX_SECONDS / (MEET - PASTS)
    pasts = unfolding(timeline, moment.pasts, PASTS, past_speed, frames_per_step=10)
    matched = "".join(circle(past[-1], 3.2, "matched") for past in moment.pasts)

    longest = round(LONGEST_FUTURE_SECONDS * FRAME_RATE_HZ)
    futures = list(zip(moment.futures, moment.shots, strict=True))
    to_a_shot = [future for future, shot in futures if shot]
    elsewhere = [future[: longest + 1] for future, shot in futures if not shot]
    others = unfolding(timeline, elsewhere, FUTURES, FUTURES_SPEED, frames_per_step=10)
    shots = unfolding(timeline, to_a_shot, FUTURES, FUTURES_SPEED, frames_per_step=5)

    taken = [
        circle(future[~np.isnan(future).any(axis=1)][-1], 6.5, timeline.appear(time, fade=0.12))
        for future, time in zip(to_a_shot, shot_times(moment), strict=True)
    ]

    return (
        f'<g class="paths past">{pasts}</g>\n'
        f'<g class="paths future">{others}</g>\n'
        f'<g class="paths shot">{shots}</g>\n'
        f'<g class="{timeline.appear(MEET)}">{matched}</g>\n'
        f'<g class="shot-taken">{"".join(taken)}</g>'
    )


def reveal_time(seconds: float) -> float:
    """When what happened ``seconds`` after the query is shown, in seconds of animation."""

    return REVEAL + seconds / REVEAL_SPEED


def query_ball(timeline: Timeline, moment: Moment) -> str:
    """The query's ball: its 5 s as a line, then what happened as a dot every 0.16 s."""

    shown, now, played = timeline.appear(0), moment.ball[-1], to_pixels(moment.ball)
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in played)
    line = f'<polyline class="paths query {timeline.trace("trail", played)}" points="{points}"/>'
    ball = circle(now, 5.5, f"ball {timeline.travel('ball', played)}")
    ring = circle(now, 10, f"ring {timeline.appear(FREEZE, fade=0.1)}")

    happened, frames_per_dot = moment.what_happened, round(0.16 / FRAME_SECONDS)
    dots = [
        circle(happened[frame], 2.6, timeline.appear(reveal_time(frame * FRAME_SECONDS), fade=0.1))
        for frame in range(frames_per_dot, len(happened), frames_per_dot)
    ]
    taken = timeline.appear(reveal_time(moment.seconds_to_shot))
    shot = circle(happened[-1], 7, f"this-shot {taken}")

    return (
        f'<g class="{shown}">{line}</g>\n<g class="reveal">{"".join(dots)}</g>\n'
        f'{ring}<g class="{shown}">{ball}</g>{shot}'
    )


def clock_label(second: int) -> str:
    return f"{second // 60}:{second % 60:02d}"


def clock(timeline: Timeline, moment: Moment) -> str:
    """The match clock: it runs, stops while the corpus is searched, and runs on."""

    now, played, to_shot = int(NOW_SECONDS), round(PREFIX_SECONDS), round(moment.seconds_to_shot)
    ticks = [(now - played + second, second * FREEZE / played) for second in range(played + 1)]
    ticks += [(now + second, reveal_time(second)) for second in range(1, to_shot + 1)]

    running = [
        text(TEXT_X, 66, f"clock {timeline.until_replaced(start, end)}", clock_label(second))
        for (second, start), (_, end) in pairwise(ticks)
    ]
    last, stops = ticks[-1]
    stopped = text(TEXT_X, 66, f"clock {timeline.appear(stops, INSTANT)}", clock_label(last))

    return "".join([*running, stopped])


def captions(timeline: Timeline, moment: Moment) -> str:
    """The line that tells the story, ending with a count that goes up with each shot."""

    shots = sorted(shot_times(moment))
    opening = [
        text(TEXT_X, CAPTION_Y, f"caption {timeline.between(start, end)}", words)
        for start, end, words in (
            (0, FREEZE, OPENING_LINE),
            (ASK, PASTS, "Has this happened before?"),
            (PASTS, shots[0], "Different roads, same place."),
        )
    ]

    classes = [timeline.until_replaced(start, end) for start, end in pairwise(shots)]
    classes.append(timeline.appear(shots[-1], INSTANT))
    counts = [
        text(TEXT_X + 28, CAPTION_Y, f"caption {shown}", f"{count} ended in a shot.")
        for count, shown in enumerate(classes, start=1)
    ]

    # An orange dot beside the count says what orange means.
    key = f'cx="{TEXT_X + 10:.1f}" cy="{CAPTION_Y - 12}" r="8"'
    dot = f'<circle class="shot-taken {timeline.appear(shots[0], INSTANT)}" {key}/>'

    return "\n".join([*opening, *counts, dot])


def notes(timeline: Timeline, moment: Moment) -> str:
    """The small print above and below the caption, and where the data is from."""

    counted = max(shot_times(moment)) + 0.5
    over = reveal_time(moment.seconds_to_shot) + 0.3
    found = f"The {len(moment.pasts)} closest moments in {moment.other_matches} other matches"
    usual = f"The usual rate is 1 in {1 / moment.shot_base_rate:.0f}."
    this_one = f'<tspan class="{timeline.appear(over)}" dx="6">This one did too.</tspan>'

    return "\n".join(
        [
            text(TEXT_X, CAPTION_Y - 38, f"note {timeline.appear(PASTS)}", found),
            text(TEXT_X, CAPTION_Y + 31, f"note {timeline.appear(counted)}", f"{usual}{this_one}"),
            text(WIDTH - MARGIN, 17, "credit", CREDIT, "end"),
        ]
    )


def times(timeline: Timeline, moment: Moment) -> str:
    """The clock's reading beside the ball, when play stops and when the shot is taken."""

    now, to_shot = int(NOW_SECONDS), moment.seconds_to_shot
    now_x, now_y = to_pixels(moment.ball[-1])
    stopped = f"time {timeline.appear(FREEZE)}"
    shot_x, shot_y = to_pixels(moment.what_happened[-1])
    taken = f"time {timeline.appear(reveal_time(to_shot))}"

    return "\n".join(
        [
            text(now_x, now_y - 20, stopped, clock_label(now), "middle"),
            text(shot_x + 4, shot_y + 28, taken, clock_label(now + round(to_shot)), "middle"),
        ]
    )


def moment_svg(moment: Moment, still: bool) -> str:
    """The whole figure: animated, or as it looks when the story is over."""

    timeline = Timeline(still)
    scrim = f'<rect y="{HEIGHT - 170}" width="560" height="170" fill="url(#scrim)"/>'  # behind text

    layers = [
        pitch(),
        players(timeline, moment),
        precedents(timeline, moment),
        query_ball(timeline, moment),
        scrim,
        clock(timeline, moment),
        captions(timeline, moment),
        notes(timeline, moment),
        times(timeline, moment),
    ]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">
<title>One moment of a match, its {len(moment.pasts)} precedents, and what happened next</title>
<defs>
<linearGradient id="turf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#153a28"/><stop offset="1" stop-color="#0c1f16"/></linearGradient>
<radialGradient id="scrim" cx="0" cy="1" r="1"><stop offset=".45" stop-color="#0c1f16" stop-opacity=".9"/><stop offset="1" stop-color="#0c1f16" stop-opacity="0"/></radialGradient>
<clipPath id="card"><rect width="{WIDTH}" height="{HEIGHT}" rx="18"/></clipPath>
</defs>
<style>{STYLE}{"".join(timeline.rules.values())}</style>
<g clip-path="url(#card)">
{"\n".join(layers)}
</g>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README's animated moment.")
    parser.add_argument("--corpus", type=Path, default=Path("outputs/corpus"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    moment = find_moment(args.corpus)
    for name, still in (("moment.svg", False), ("moment-still.svg", True)):
        (args.out_dir / name).write_text(moment_svg(moment, still), encoding="utf-8")

    print(
        f"{sum(moment.shots)} of {len(moment.shots)} precedents ended in a shot "
        f"(base rate {moment.shot_base_rate:.1%}); drawn in {args.out_dir}"
    )


if __name__ == "__main__":
    main()
