#!/usr/bin/env python3
"""PreToolUse guard: block destructive commands and edits to protected files.

Claude Code pipes the tool call as JSON on stdin. Exit code 2 blocks the call and
shows stderr to the agent. Kept compatible with the system python3 (3.9).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

# --- Bash ------------------------------------------------------------------------------------

BLOCKED_COMMANDS = [
    (
        r"\brm\s+(-[a-zA-Z]*[rRf][a-zA-Z]*\s+)+",
        "recursive/forced rm; delete specific files with plain `rm <file>` or ask the user",
    ),
    (r"\bgit\s+push\b.*(--force\b|--force-with-lease\b|\s-f\b|\s\+\S)", "force push"),
    (
        r"\bgit\s+push\b.*\b(master|main)\b",
        "pushing to the default branch; push a feature branch and open a PR",
    ),
    (r"\bgit\s+reset\s+.*--hard\b", "git reset --hard discards work"),
    (r"\bgit\s+clean\s+.*-[a-zA-Z]*f", "git clean -f deletes untracked files"),
    (
        r"\bgit\s+(checkout|restore)\s+(.*\s)?(--\s+)?\.(\s|$)",
        "discarding all working-tree changes",
    ),
    (r"\bgit\s+branch\s+.*-D\b", "force-deleting a branch"),
    (r"\bgit\s+(commit|push|merge|rebase)\b.*--no-verify\b", "--no-verify skips the quality gate"),
    (r"\bgit\s+commit\b.*\s-n\b", "-n skips the quality gate"),
    (r"\bgit\s+config\b.*core\.hooksPath", "changing git hooks configuration"),
    (r"\bgit\s+(filter-branch|filter-repo)\b", "rewriting history"),
    (r"\bgit\s+stash\s+(drop|clear)\b", "dropping stashed work"),
    (r"\b(chmod|chown)\s+-R\b", "recursive permission changes"),
    (r"\bfind\b.*\s-delete\b", "find -delete"),
    (r"\bgh\s+repo\s+(delete|edit)\b", "changing the GitHub repository"),
    (r"\bhf\s+(upload|repo)\b|huggingface-cli\s+upload", "uploading to Hugging Face"),
    (
        r"\b(pip|uv\s+pip)\s+install\b",
        "ad-hoc installs; use `uv add` / `uv add --dev` so pyproject.toml and uv.lock stay in sync",
    ),
    (r"(^|[;&|]\s*)sudo\b", "sudo"),
]

RAW_DATA_WRITE = re.compile(r"\b(rm|mv|cp|tee|truncate|dd|touch|mkdir|ln)\b|sed\s+-i|>")


def check_bash(command: str) -> str:
    for pattern, reason in BLOCKED_COMMANDS:
        if re.search(pattern, command):
            return reason
    if "data/raw" in command and RAW_DATA_WRITE.search(command):
        return "data/raw/ is read-only source data"
    return ""


# --- Edit / Write ----------------------------------------------------------------------------

PROTECTED_PATHS = [
    ("data/raw/", "data/raw/ is read-only source data"),
    ("uv.lock", "uv.lock is generated; change dependencies with `uv add` / `uv remove`"),
    (".git/", "do not touch git internals"),
    (".githooks/", "the git hooks are the quality gate; ask the user to change them"),
    (".claude/hooks/", "the agent guardrails are user-owned; ask the user to change them"),
    (".claude/settings.json", "the agent guardrails are user-owned; ask the user to change them"),
    (".github/workflows/", "CI is user-owned; ask the user to change it"),
    ("scripts/check.sh", "the quality gate is user-owned; ask the user to change it"),
]

# Sections of pyproject.toml that configure the checks. Agents may add dependencies or
# packages, but must not loosen the rules to make their code pass.
GUARDED_PYPROJECT_SECTIONS = re.compile(r"^\[+tool\.(ruff|mypy|importlinter|pytest)", re.MULTILINE)

SUPPRESSIONS = [
    (r"#\s*noqa", "`# noqa`"),
    (r"#\s*type:\s*ignore", "`# type: ignore`"),
    (r"#\s*pragma:\s*no\s*cover", "`# pragma: no cover`"),
    (r"#\s*fmt:\s*(off|skip)", "`# fmt: off/skip`"),
    (r"@pytest\.mark\.(skip|xfail)\b|pytest\.skip\(|pytest\.xfail\(", "skipping/xfailing tests"),
]


def relative(path: str, project_dir: Path) -> str:
    try:
        return Path(path).resolve().relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return path


def file_after(tool: str, tool_input: dict, before: str) -> str:
    """The file's full text as it would be after this tool call."""
    if tool == "Write":
        return tool_input.get("content", "")
    edits = tool_input.get("edits") if tool == "MultiEdit" else [tool_input]
    after = before
    for edit in edits or []:
        old, new = edit.get("old_string", ""), edit.get("new_string", "")
        after = after.replace(old, new) if edit.get("replace_all") else after.replace(old, new, 1)
    return after


def guarded_sections(pyproject: str) -> list[str]:
    """The text of every [tool.ruff*], [tool.mypy*], ... table, in order."""
    chunks = re.split(r"(?m)^(?=\[)", pyproject)
    return [c.strip() for c in chunks if GUARDED_PYPROJECT_SECTIONS.match(c)]


def check_edit(tool: str, tool_input: dict, project_dir: Path) -> str:
    raw_path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    rel = relative(raw_path, project_dir)
    for prefix, reason in PROTECTED_PATHS:
        if rel == prefix.rstrip("/") or rel.startswith(prefix):
            return f"{rel}: {reason}"
    if tool == "NotebookEdit" or Path(rel).is_absolute():
        return ""  # notebooks, and files outside the project, are not policed

    path = Path(raw_path)
    before = path.read_text() if path.is_file() else ""
    after = file_after(tool, tool_input, before)

    if rel == "pyproject.toml" and guarded_sections(before) != guarded_sections(after):
        return (
            "pyproject.toml: the [tool.ruff/mypy/importlinter/pytest] sections are user-owned; "
            "do not loosen the checks to make code pass"
        )

    if rel.endswith(".py"):
        for pattern, label in SUPPRESSIONS:
            if len(re.findall(pattern, after)) > len(re.findall(pattern, before)):
                return f"{rel}: adding {label} is not allowed; fix the underlying problem, or stop and ask the user"
    return ""


def main() -> int:
    payload = json.load(sys.stdin)
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {}) or {}
    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")

    if tool == "Bash":
        reason = check_bash(tool_input.get("command", ""))
    elif tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        reason = check_edit(tool, tool_input, project_dir)
    else:
        reason = ""

    if reason:
        print(f"Blocked by project guardrail: {reason}. See AGENTS.md.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
