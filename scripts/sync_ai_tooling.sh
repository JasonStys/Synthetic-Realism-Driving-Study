#!/usr/bin/env bash
# Generate Cursor project rules from CLAUDE.md (repo root). .cursor/ is gitignored.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RULE="$ROOT/.cursor/rules/karpathy-guidelines.mdc"
mkdir -p "$(dirname "$RULE")"
{
  cat <<'EOF'
---
description: BTL++ guidelines + project context (generated — edit CLAUDE.md and re-run scripts/sync_ai_tooling.sh)
alwaysApply: true
---

EOF
  cat "$ROOT/CLAUDE.md"
} > "$RULE"
echo "Wrote $RULE"
