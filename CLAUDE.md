# Agent context — Critical Realism Threshold (Autonomous Perception)

**Full narrative + paths:** root `README.md` and `.cursor/rules/project-context.mdc` (Cursor loads the latter automatically).

**One-liner:** Find the **Critical Realism Threshold** and **Informational ROI** across **L1 Synscapes** (visual/PBR), **L2 UrbanSyn** (fog/haze + Drago TMO), **L3 RealDriveSim** (adverse weather + LiDAR–camera fusion).

**Status:** Phase 0 **standardization complete** → **Stage 1 Synthetic Foundation** (100-epoch BTL++ pretrain).

**Protocol SSOT:** `phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`

**Non-negotiables:** 7,539 images/cohort; ~3,632 px² median bbox (protocol); 3-class Car/Ped/Truck; Mixup in Stage 1; **FC reinit** before real adaptation; **10%** real increments in Stage 2; **396** planned adaptation configs (3×3×4×11).

**Hardware:** 2× NVIDIA RTX A5500 (24 GB each).

**Notebooks:** use Cursor `EditNotebook` only — never raw JSON/script writes to `.ipynb` (see `.cursor/rules/notebook-editing.mdc`).
