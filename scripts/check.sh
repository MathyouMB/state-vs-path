#!/usr/bin/env bash
# The one quality gate. Agents, the pre-commit hook and CI all run this.
#   scripts/check.sh          full gate
#   scripts/check.sh --fast   skip the test suite
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

step "ruff format --check"; uv run --quiet ruff format --check .
step "ruff check";          uv run --quiet ruff check .
step "mypy";                uv run --quiet mypy
step "import contracts";    uv run --quiet lint-imports --no-cache
if [[ "${1:-}" != "--fast" ]]; then
  step "pytest";            uv run --quiet pytest -q -p no:cacheprovider
fi
printf '\nAll checks passed.\n'
