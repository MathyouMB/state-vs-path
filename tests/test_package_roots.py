"""Tests import a package's exported names from its root (D43).

import-linter checks the same for `src/`. It cannot read the tests, which are not a package.
"""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
PACKAGES = {
    init.parent.name
    for init in (TESTS.parent / "src").rglob("__init__.py")
    if not (init.parents[1] / "__init__.py").exists()
}


def is_exported(module: str, name: str) -> bool:
    """Whether the package's root exports this very name from this module."""

    root = import_module(module.split(".")[0])
    if name not in getattr(root, "__all__", []):
        return False
    return getattr(import_module(module), name, None) is getattr(root, name)


def exported_names_imported_from_a_file(source: str) -> list[str]:
    return [
        f"{node.module}.{alias.name}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
        if "." in node.module and node.module.split(".")[0] in PACKAGES
        for alias in node.names
        if is_exported(node.module, alias.name)
    ]


def test_tests_import_exported_names_from_the_root() -> None:
    files = sorted(TESTS.rglob("*.py"))

    found = {
        str(file.relative_to(TESTS)): exported_names_imported_from_a_file(
            file.read_text(encoding="utf-8")
        )
        for file in files
    }

    assert {file: names for file, names in found.items() if names} == {}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from situation_corpus import load_corpus", []),
        (
            "from situation_corpus.corpus import load_corpus",
            ["situation_corpus.corpus.load_corpus"],
        ),
        (
            "def f():\n    from situation_corpus.corpus import load_corpus",
            ["situation_corpus.corpus.load_corpus"],
        ),
        ("from situation_corpus.corpus import ENDED_INSIDE_WINDOW", []),
        ("from cli.main import main", []),
        ("from collections.abc import Sequence", []),
    ],
)
def test_only_exported_names_count(source: str, expected: list[str]) -> None:
    found = exported_names_imported_from_a_file(source)

    assert found == expected
