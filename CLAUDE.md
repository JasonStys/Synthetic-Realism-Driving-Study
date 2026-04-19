# CLAUDE.md — shared context for Cursor and Claude Code

**Single source of truth:** edit this file only for behavioral + project rules. It is committed. Tool-specific files under `.cursor/` and `.claude/` are **local and gitignored**—generate them on each machine after clone.

| Tool | What to run / where |
|------|---------------------|
| **Cursor** | `./scripts/sync_ai_tooling.sh` → creates `.cursor/rules/karpathy-guidelines.mdc` from this file (`alwaysApply`). |
| **Claude Code** | `npx claude-code-templates@latest` (see [claude-code-templates](https://github.com/davila7/claude-code-templates)) to install agents, commands, hooks, and settings into `.claude/`, or configure by hand. |

**Optional GitHub MCP (Claude Code / compatible hosts):** copy `tooling/mcp.github.json.example` to repo-root `.mcp.json` (gitignored), replace the token placeholder, and ensure Node/`npx` is available.

**Parity:** Cursor does not run Claude Code slash commands or PostToolUse hooks. Use the same *substance* here in `CLAUDE.md`; use editor **Format on Save** (e.g. Black) if you want Python formatting similar to a Claude Code `black` hook.

---

## Behavioral guidelines

These bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think before coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity first

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that **your** changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### 4. Goal-driven execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## Project-specific (Synthetic-Realism-Study / BTL++)

Upstream: [forrestchang/andrej-karpathy-skills](https://github.com/forrestchang/andrej-karpathy-skills).

- **Repro & protocol:** `docs/REPRO_STAGE1.md`, `docs/STAGE2_PLAN.md`, `phase1_model_training/configs/protocol.yaml` (index: `docs/README.md`).
- **Training / eval:** `phase1_model_training/train/` (`btl_stage2_yolo.py`, `metrics.py`, Stage 1 heads).
- **Scope:** YOLOv8/v10 × L1–L3; frozen release `phase1_model_training/outputs/releases/v1.0.3/` (weight binaries gitignored).
- **Data:** `Datasets/` local/cluster only; COCO prep: `phase1_model_training/scripts/prepare_real_val_coco.py`.
