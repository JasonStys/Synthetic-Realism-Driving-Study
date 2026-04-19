#!/usr/bin/env bash
# Generate Cursor project rules from docs/AGENT_CONTEXT.md. .cursor/ is gitignored.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/docs/AGENT_CONTEXT.md"
RULE="$ROOT/.cursor/rules/karpathy-guidelines.mdc"
if [[ ! -f "$SRC" ]]; then
  echo "Missing $SRC (clone should include docs/AGENT_CONTEXT.md)" >&2
  exit 1
fi
mkdir -p "$(dirname "$RULE")"
{
  cat <<'EOF'
---
description: BTL++ guidelines + project context (generated — edit docs/AGENT_CONTEXT.md and re-run scripts/sync_ai_tooling.sh)
alwaysApply: true
---

EOF
  cat "$SRC"
} > "$RULE"
echo "Wrote $RULE"
