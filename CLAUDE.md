# CLAUDE.md

Cursor loads the same guidelines from `.cursor/rules/karpathy-guidelines.mdc` — keep the two files in sync when you edit.

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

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

- **Repro & protocol:** `REPRO_STAGE1.md`, `STAGE2_PLAN.md`, `phase1_model_training/configs/protocol.yaml`.
- **Training / eval:** `phase1_model_training/train/` (`btl_stage2_yolo.py`, `metrics.py`, Stage 1 heads).
- **Scope:** YOLOv8/v10 × L1–L3; frozen release `phase1_model_training/outputs/releases/v1.0.3/` (weight binaries gitignored).
- **Data:** `Datasets/` local/cluster only; COCO prep: `phase1_model_training/scripts/prepare_real_val_coco.py`.
- **Claude Code:** `.claude/agents/`, `.claude/commands/`, and `.claude/settings.json` are derived from [davila7/claude-code-templates](https://github.com/davila7/claude-code-templates) (MIT): git permissions, `.env` read denials, MCP timeouts, and post-edit `black` on `.py` files. Optional GitHub MCP: copy `.mcp.json.example` → `.mcp.json` and set a token. Add more components with `npx claude-code-templates@latest` when Node/npm is available. **Cursor:** the same `.md` files are useful as prompts or @-referenced context; Cursor does not execute Claude Code slash commands or hooks—use Editor Format on Save / your own formatters for Python if you want parity with the `black` hook.
