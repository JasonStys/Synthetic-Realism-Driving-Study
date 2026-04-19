# Documentation map

Long-form narrative and reproducibility docs live here so the **repository root** stays small: protocol code under `phase1_model_training/`, this folder for prose.

| Document | Purpose |
|----------|---------|
| [`AGENT_CONTEXT.md`](AGENT_CONTEXT.md) | Agent guidelines + BTL++ context (**edit this**). Optional: `cp docs/AGENT_CONTEXT.md CLAUDE.md` for tools that require a root `CLAUDE.md` (gitignored). |
| [`REPRO_STAGE1.md`](REPRO_STAGE1.md) | Frozen Stage 1 (`v1.0.3`) YOLO-only repro: jobs, hashes, environment. |
| [`STAGE2_PLAN.md`](STAGE2_PLAN.md) | Stage 2 adaptation narrative, forensic results, gates, Slurm notes. |
| [`FINDINGS_AND_PROCESS.md`](FINDINGS_AND_PROCESS.md) | Process log, decisions, and cross-cutting findings. |

**Elsewhere (by phase)**

| Location | Contents |
|----------|----------|
| [`phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`](../phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md) | Experiment plan pointers. |
| [`phase1_model_training/configs/protocol.yaml`](../phase1_model_training/configs/protocol.yaml) | Protocol single source of truth (YAML). |
| [`phase2_generative/docs/DSI_L4_PROTOCOL.md`](../phase2_generative/docs/DSI_L4_PROTOCOL.md) | L4 / generative protocol notes. |
| [`README.md`](../README.md) | Project overview and top-level layout. |

**Environment**

```bash
pip install -r requirements/phase1.txt
pip install -r requirements/train.txt
```

**Cursor rules:** from repo root, `./scripts/sync_ai_tooling.sh` generates `.cursor/rules/karpathy-guidelines.mdc` from **`docs/AGENT_CONTEXT.md`** (local `.cursor/` is gitignored).
