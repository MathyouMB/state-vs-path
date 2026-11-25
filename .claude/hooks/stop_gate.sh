#!/usr/bin/env bash
# Stop: the agent may not finish while the quality gate is red.
set -uo pipefail
payload=$(cat)
cd "${CLAUDE_PROJECT_DIR:-.}"
# Nothing changed -> nothing to check.
if [[ -z "$(git status --porcelain -- '*.py' pyproject.toml uv.lock)" ]]; then exit 0; fi
# Already blocked once this turn: still block, but say so, so the agent doesn't loop silently.
active=$(echo "$payload" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("stop_hook_active", False))')
if ! out=$(scripts/check.sh 2>&1); then
  echo "scripts/check.sh is failing. Fix the problems below before finishing (do not weaken the checks):" >&2
  echo "$out" | tail -60 >&2
  if [[ "$active" == "True" ]]; then
    echo "(This is a repeat failure. If you cannot fix it, stop and explain the blocker to the user.)" >&2
  fi
  exit 2
fi
exit 0
