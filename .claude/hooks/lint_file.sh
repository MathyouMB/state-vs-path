#!/usr/bin/env bash
# PostToolUse: auto-format + auto-fix the edited Python file, then report what is left.
# Exit 2 sends the remaining problems back to the agent so it fixes them immediately.
set -uo pipefail
file=$(python3 -c 'import json,sys; i=json.load(sys.stdin).get("tool_input",{}); print(i.get("file_path") or "")')
[[ "$file" == *.py && -f "$file" ]] || exit 0
cd "${CLAUDE_PROJECT_DIR:-.}"
case "$(cd "$(dirname "$file")" && pwd -P)/" in "$(pwd -P)/"*) ;; *) exit 0 ;; esac  # outside project
uv run --quiet ruff format --quiet "$file" >/dev/null 2>&1
uv run --quiet ruff check --fix --quiet "$file" >/dev/null 2>&1
out=$( { uv run --quiet ruff check --output-format concise "$file"; uv run --quiet mypy "$file" 2>&1 | grep -E "^$file|^${file#"$PWD/"}" ; } 2>&1 )
if [[ -n "$(echo "$out" | grep -E ':[0-9]+:' )" ]]; then
  echo "Lint/type problems remain in $file — fix them now:" >&2
  echo "$out" >&2
  exit 2
fi
exit 0
