"""Packages import each other's names from the package root, never from a file inside it (D43)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).parents[1]
PACKAGES = {init.parent.name for init in (REPOSITORY / "src").glob("*/__init__.py")}


def imports_past_a_root(source: str, own_package: str) -> list[str]:
    """The modules inside other packages that the source imports from."""

    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
    other_packages = PACKAGES - {own_package}
    return [name for name in imported if "." in name and name.split(".")[0] in other_packages]


@pytest.mark.parametrize("folder", ["src", "tools"])
def test_packages_import_each_other_from_the_root(folder: str) -> None:
    files = sorted((REPOSITORY / folder).glob("*/**/*.py"))

    past_a_root = {
        str(file.relative_to(REPOSITORY)): modules
        for file in files
        if (
            modules := imports_past_a_root(
                file.read_text(encoding="utf-8"), file.relative_to(REPOSITORY / folder).parts[0]
            )
        )
    }

    assert files
    assert past_a_root == {}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from evaluation import load_corpus", []),
        ("from evaluation.corpus import load_corpus", ["evaluation.corpus"]),
        ("import evaluation.corpus", ["evaluation.corpus"]),
        ("def f():\n    from evaluation.corpus import load_corpus", ["evaluation.corpus"]),
        ("from cli.main import main", []),
        ("from .corpus import load_corpus", []),
        ("from collections.abc import Sequence", []),
    ],
)
def test_only_files_inside_other_packages_count(source: str, expected: list[str]) -> None:
    found = imports_past_a_root(source, own_package="cli")

    assert found == expected
