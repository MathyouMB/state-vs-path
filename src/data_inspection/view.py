"""Terminal rendering helpers for dataset inspection results.

Everything here is presentation only: it takes InspectionResult objects (or
plain status strings) and returns text. Colour is used only when stdout is a
TTY and NO_COLOR is unset.
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
from pathlib import Path
from pprint import pformat

from .inspection import InspectionResult

MAX_WIDTH = 100
LABEL_WIDTH = 22
INDENT = "  "

SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Overview",
        [
            ("Match", "match"),
            ("Tracking file", "tracking_file"),
            ("Sampling rate", "sampling_rate"),
            ("Frames read", "frames"),
        ],
    ),
    (
        "Identity & time",
        [
            ("Match ID", "match_id"),
            ("Frame number", "frame_number"),
            ("Timestamp / clock", "clock"),
            ("Player / track ID", "player_id"),
            ("Team", "team"),
            ("Home players", "home_players"),
            ("Away players", "away_players"),
        ],
    ),
    (
        "Space & motion",
        [
            ("Player position", "player_position"),
            ("Ball position", "ball_position"),
            ("Velocity", "velocity"),
            ("Pitch / coordinates", "pitch"),
            ("Attacking direction", "attacking_direction"),
        ],
    ),
    (
        "Quality & events",
        [
            ("Visibility / missing", "visibility"),
            ("Events", "events"),
        ],
    ),
]


# --- styling -----------------------------------------------------------------


def _use_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


_CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "cyan": "36"}


def style(text: str, *names: str) -> str:
    """Wrap *text* in ANSI codes for the given style names, if colour is on."""

    if not names or not _use_color():
        return text
    codes = ";".join(_CODES[name] for name in names)
    return f"\033[{codes}m{text}\033[0m"


def width() -> int:
    """Usable output width: the terminal width, capped for readability."""

    return min(shutil.get_terminal_size((MAX_WIDTH, 24)).columns, MAX_WIDTH)


# --- status ------------------------------------------------------------------


def status_kind(status: str) -> str:
    """Classify a free-text status as 'ok', 'partial' or 'error'."""

    lowered = status.lower()
    if lowered.startswith("loaded"):
        return "ok"
    if lowered.startswith("sample-only"):
        return "partial"
    return "error"


_BADGES = {
    "ok": ("✔ LOADED", "green"),
    "partial": ("◐ PARTIAL", "yellow"),
    "error": ("✘ PROBLEM", "red"),
}


def status_badge(status: str) -> str:
    text, color = _BADGES[status_kind(status)]
    return style(text, "bold", color)


# --- building blocks ---------------------------------------------------------


def header(title: str, status: str) -> str:
    """A full-width banner: '══ Title ═══…═══ ✔ LOADED'."""

    badge = status_badge(status)
    plain_badge = _BADGES[status_kind(status)][0]
    fill = max(width() - len(title) - len(plain_badge) - 6, 3)
    return f"{style('══', 'cyan')} {style(title, 'bold')} {style('═' * fill, 'cyan')} {badge}"


def section(title: str) -> str:
    return f"\n{style(title.upper(), 'bold', 'cyan')}"


def shorten_path(value: str) -> str:
    """Show paths relative to the current directory when possible."""

    try:
        return str(Path(value).resolve().relative_to(Path.cwd()))
    except (ValueError, OSError):
        return value


def field_row(label: str, value: str) -> str:
    """An aligned 'label  value' row; long or ';'-separated values wrap underneath."""

    prefix = INDENT + label.ljust(LABEL_WIDTH)
    hang = " " * len(prefix)
    text_width = max(width() - len(prefix), 30)
    parts = [part.strip() for part in value.split("; ") if part.strip()] or ["—"]

    lines: list[str] = []
    for part in parts:
        bullet = "" if len(parts) == 1 else "• "
        wrapped = textwrap.wrap(
            part, text_width - len(bullet), break_long_words=False, break_on_hyphens=False
        ) or [""]
        for line_index, line in enumerate(wrapped):
            marker = bullet if line_index == 0 else " " * len(bullet)
            lines.append(marker + line)
    first, *rest = lines
    return "\n".join([style(prefix, "dim") + first, *(hang + line for line in rest)])


def bullet_list(items: list[str]) -> str:
    text_width = width() - len(INDENT) - 2
    out = []
    for item in items:
        wrapped = textwrap.wrap(item, text_width) or [""]
        out.append(INDENT + "• " + wrapped[0])
        out.extend(INDENT + "  " + line for line in wrapped[1:])
    return "\n".join(out)


def pretty_block(value: object) -> str:
    """Pretty-print a nested value, indented, in dim text."""

    body = pformat(value, width=width() - len(INDENT), sort_dicts=False)
    return "\n".join(style(INDENT + line, "dim") for line in body.splitlines())


# --- public renderers --------------------------------------------------------


def format_result(result: InspectionResult) -> str:
    """Render one inspection as a sectioned, wrapped terminal report."""

    lines = [header(result.dataset, result.status)]
    if status_kind(result.status) != "ok" or ";" in result.status:
        lines.append(field_row("Status", result.status))

    for title, fields in SECTIONS:
        lines.append(section(title))
        for label, attr in fields:
            value = getattr(result, attr)
            if attr == "tracking_file":
                value = shorten_path(value)
            lines.append(field_row(label, value))

    if result.example_frame is not None:
        lines.append(section("Example frame"))
        lines.append(pretty_block(result.example_frame))

    if result.notes:
        lines.append(section("Notes"))
        lines.append(bullet_list(result.notes))

    return "\n".join(lines)


def format_message(dataset: str, status: str) -> str:
    """Render a dataset that could not be inspected (absent or failed)."""

    return "\n".join([header(dataset, status), field_row("Status", status)])


def format_summary(rows: list[tuple[str, str, str]]) -> str:
    """A compact table of (dataset, status, sampling rate) for all datasets run."""

    name_w = max([len("Dataset")] + [len(name) for name, _, _ in rows])
    badge_w = max(len(text) for text, _ in _BADGES.values())
    rate_w = max(width() - name_w - badge_w - 8, 20)

    out = [style("══ Summary " + "═" * max(width() - 11, 3), "cyan")]
    out.append(
        style(
            f"{INDENT}{'Dataset'.ljust(name_w)}  {'Status'.ljust(badge_w)}  Sampling rate", "bold"
        )
    )
    for name, status, rate in rows:
        plain = _BADGES[status_kind(status)][0]
        badge = status_badge(status) + " " * (badge_w - len(plain))
        rate_text = textwrap.shorten(rate, rate_w, placeholder="…") if rate else "—"
        out.append(f"{INDENT}{name.ljust(name_w)}  {badge}  {rate_text}")
    return "\n".join(out)
