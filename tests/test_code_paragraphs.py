"""The code in `src/` is written in paragraphs, separated by blank lines (D45).

Ruff has no rule for blank lines inside a function. These two find code that runs on without a
pause. Where a paragraph should end is for the writer to decide.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MAX_PARAGRAPH_LINES = 8
SHORT_BODY_LINES = 5

AFTER_BLOCK = "add a blank line after the block above"
LONG_PARAGRAPH = f"split this paragraph, it is longer than {MAX_PARAGRAPH_LINES} lines"

Body = list[ast.stmt]


def bodies(tree: ast.Module) -> Iterator[Body]:
    """Every indented body inside a function, the function's own included."""

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from bodies_of_function(node)


def bodies_of_function(node: ast.AST) -> Iterator[Body]:
    """A function's bodies, without those of the functions and classes defined inside it."""

    for name in ("body", "orelse", "finalbody"):
        body = getattr(node, name, None)
        if not isinstance(body, list):  # a lambda's or a conditional's body is one expression
            continue
        if statements := body[1:] if is_docstring(body) else body:
            yield statements

    for child in ast.iter_child_nodes(node):
        if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield from bodies_of_function(child)


def is_docstring(body: Body) -> bool:
    """Whether the body starts with a string, which is not part of its first paragraph."""

    match body:
        case [ast.Expr(value=ast.Constant(value=str())), *_]:
            return True
        case _:
            return False


def is_block(statement: ast.stmt) -> bool:
    return hasattr(statement, "body") or isinstance(statement, ast.Match)


def is_guard(statement: ast.stmt) -> bool:
    """An `if` that only leaves: raises, returns, continues or breaks."""

    return (
        isinstance(statement, ast.If)
        and not statement.orelse
        and len(statement.body) == 1
        and isinstance(statement.body[0], ast.Raise | ast.Return | ast.Continue | ast.Break)
    )


def first_line(statement: ast.stmt) -> int:
    decorators = getattr(statement, "decorator_list", [])
    return min([statement.lineno, *(decorator.lineno for decorator in decorators)])


def last_line(statement: ast.stmt) -> int:
    return statement.end_lineno or statement.lineno


def own_lines(statement: ast.stmt) -> int:
    """A statement's lines, without the body of a block: that has paragraphs of its own."""

    if isinstance(statement, ast.Match):
        return 1

    body = getattr(statement, "body", None)
    end = first_line(body[0]) if body else last_line(statement) + 1
    return max(1, end - first_line(statement))


def paragraphs(body: Body, lines: list[str]) -> list[Body]:
    """The body's statements, grouped by the blank lines between them."""

    grouped = [[body[0]]]
    for previous, statement in pairwise(body):
        between = lines[last_line(previous) : first_line(statement) - 1]
        if any(not line.strip() for line in between):
            grouped.append([])
        grouped[-1].append(statement)
    return grouped


def missing_pauses(source: str) -> list[tuple[int, str]]:
    """The line and the problem of each place that breaks a rule."""

    lines = source.splitlines()
    found = []
    for body in bodies(ast.parse(source)):
        is_short = last_line(body[-1]) - first_line(body[0]) < SHORT_BODY_LINES

        for paragraph in paragraphs(body, lines):
            for previous, statement in pairwise(paragraph):
                consecutive_guards = is_guard(previous) and is_guard(statement)
                if is_block(previous) and not consecutive_guards and not is_short:
                    found.append((first_line(statement), AFTER_BLOCK))

            is_pair = len(paragraph) <= 2  # such as a setup line and the one long call that uses it
            if not is_pair and sum(map(own_lines, paragraph)) > MAX_PARAGRAPH_LINES:
                found.append((first_line(paragraph[0]), LONG_PARAGRAPH))

    return sorted(found)


def test_the_code_is_written_in_paragraphs() -> None:
    files = sorted((ROOT / "src").rglob("*.py"))

    found = [
        f"{file.relative_to(ROOT)}:{line}: {problem}"
        for file in files
        for line, problem in missing_pauses(file.read_text(encoding="utf-8"))
    ]

    assert not found, "\n".join(found)


ASSIGNMENTS = [f"a{number} = {number}" for number in range(MAX_PARAGRAPH_LINES + 1)]
LONG_CALL = ["b = f(", *(f"    a{number}," for number in range(MAX_PARAGRAPH_LINES)), ")"]
LOOP = ["for x in y:", "    f(x)"]
GUARD = ["if x:", "    return"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(ASSIGNMENTS, [(2, LONG_PARAGRAPH)], id="long paragraph"),
        pytest.param(ASSIGNMENTS[:-1], [], id="paragraph at the limit"),
        pytest.param([*ASSIGNMENTS[:4], "", *ASSIGNMENTS[4:]], [], id="split paragraph"),
        pytest.param(["a = 1", *LONG_CALL], [], id="setup line and one long call"),
        pytest.param(
            ["a = 1", *LONG_CALL, "c = 1"], [(2, LONG_PARAGRAPH)], id="long call and more"
        ),
        pytest.param([*LOOP, *ASSIGNMENTS[:4]], [(4, AFTER_BLOCK)], id="no pause after a loop"),
        pytest.param([*LOOP, "", *ASSIGNMENTS[:4]], [], id="pause after a loop"),
        pytest.param([*LOOP, "", "# Why.", *ASSIGNMENTS[:4]], [], id="pause before a comment"),
        pytest.param([*LOOP, "return y"], [], id="short body"),
        pytest.param(['"""Doc."""', *ASSIGNMENTS[:-1]], [], id="docstring does not count"),
        pytest.param([*GUARD, *GUARD, *GUARD], [], id="guards in a row"),
        pytest.param([*GUARD, *GUARD, *LOOP], [(6, AFTER_BLOCK)], id="no pause after the guards"),
    ],
)
def test_only_code_without_pauses_is_found(
    body: list[str], expected: list[tuple[int, str]]
) -> None:
    source = "\n".join(["def f():", *(f"    {line}" for line in body)])

    found = missing_pauses(source)

    assert found == expected


def test_nested_functions_are_checked_once() -> None:
    inner = [f"        {line}" for line in ASSIGNMENTS]
    source = "\n".join(["def outer():", "    def inner():", *inner])

    found = missing_pauses(source)

    assert found == [(3, LONG_PARAGRAPH)]
