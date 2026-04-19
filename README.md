<div align="center">

# The Critical Realism Threshold in Autonomous Perception

### Informational ROI Across Simulation Fidelity, Functional Realism, and Safety Robustness

Evan Petersen, Malcolm Zartman, Jaiden Camp, Jason Stys, Carson Cooley, Kian Khederzadeh


<img src="phase0_data_prep/figures/pipelineDiagram.png" width="620"/>

</div>

## Research objective

This project identifies the **Critical Realism Threshold**—the point where adding visual or physical complexity to a simulation **stops yielding significant gains** and may introduce **simulation artifacts**. We measure **Informational ROI** across three distinct simulation dimensions to determine which synthetic foundation produces the most **transferable feature representations** for real-world autonomous driving.

## Experimental hierarchy (three levels)

Every model is tested across three progressively complex simulation layers:

| Level | Foundation | Dimension |
|-------|------------|-----------|
| **L1** | **Synscapes** | **Visual fidelity** — photoreal baseline; high-resolution textures and **PBR**. |
| **L2** | **UrbanSyn** | **Functional realism** — ROI of atmospheric physics (participating media: fog/haze) and **Drago** tonemapping to preserve semantic detail in high-contrast scenes. |
| **L3** | **RealDriveSim** | **Safety robustness** — **reliability floor** under extreme adverse weather (e.g. heavy rain, night) with **multi-modal sensor redundancy** (LiDAR–camera fusion). |

**Protocol SSOT:** [`phase1_model_training/configs/protocol.yaml`](phase1_model_training/configs/protocol.yaml) · operational narrative: [`docs/STAGE2_PLAN.md`](docs/STAGE2_PLAN.md) · Stage 1 repro: [`docs/REPRO_STAGE1.md`](docs/REPRO_STAGE1.md)

**Documentation index:** [`docs/README.md`](docs/README.md) (narrative docs, env setup, where everything lives).

## Phase 0: mandatory scientific standardization (complete)

To ensure a fair comparison, all BTL cohorts were audited for parity:

| Constraint | Target |
|------------|--------|
| **Volume parity** | **7,539** images per cohort (UrbanSyn defines the cap; Synscapes and RealDriveSim are randomly subsampled). |
| **Scale alignment** | Median bounding box area **~3,632 px²** (±5% protocol band) to mitigate the simulation-to-reality **scale gap**. |
| **Statistical parity** | **Jensen–Shannon divergence (JSD) < 0.10** relative to the UrbanSyn reference (class/scale distributions). |
| **Multi-modal integrity (L3)** | Verified **four-link chain** — RGB, LiDAR (`.bin`), 3D labels, calibration — for all **7,539** L3 frames where required. |

Supporting scripts and audits live under **`phase0_data_prep/`** (notebooks, `results/*.csv`, `scripts/btl_balance_hf_slice.py`, etc.). **Training and Slurm logs** (`*.log`, including `phase1_model_training/logs/`) are intentionally **not** in git—keep them on the cluster or attach to releases if you need archival copies.

## Training protocol: Bridged Transfer++ (BTL++)

A **two-stage** framework isolates transferable features and separates synthetic pretraining from real adaptation.

### Stage 1 — Synthetic foundation (Phase 1, current)

- **Loop:** **100-epoch** pretraining on standardized synthetic cohorts.
- **Architectures (codebase):** entrypoints exist for **YOLOv8**, **YOLOv10**, **Faster R-CNN**, and **DINO** (`phase1_model_training/train/`).
- **Architectures (frozen repro / paper core to date):** **`v1.0.3` = 6 runs** — **YOLOv8 + YOLOv10 × L1/L2/L3** only (`docs/REPRO_STAGE1.md`). Faster R-CNN and DINO are **not** part of that frozen release until the engine cohort completes.
- **Regularization:** **Mixup** is mandatory to improve discriminative power.

### The bridge — FC reinitialization

Immediately after Stage 1, the final linear classifier (the **synthetic head**) is **discarded and reinitialized** with random weights. This strips **simulation fingerprints**—patterns that do not exist in the real world—before real fine-tuning.

### Stage 2 — real adaptation (the BTL loop)

- **Loop:** Rapid adaptation on real-world data. **`protocol.yaml`** lists **Cityscapes**, **KITTI**, and **BDD100K**; **Waymo** is optional when available.
- **Executed & forensically locked (to date):** **YOLOv8 + YOLOv10**, **L1–L3**, **Cityscapes + KITTI** adaptation ladders (`v2.0.0`, `v2.1.0`) plus **`v2.*_forensic`** single-GPU re-eval (`docs/STAGE2_PLAN.md`). **BDD100K** and **Waymo** are **not** claimed as completed here unless you add matching `outputs/eval_reports/` artifacts.
- **Increments:** Real data is added in **10% steps** (0% → 100%) to locate the **efficiency bridge** (diminishing mAP\(_{50:95}\) gain per step under the forensic rule; **0→10%** excluded as FC cold-start).
- **Full matrix (planning-level):** **4 architectures × 3 foundation levels × 3 real datasets × 11 increments = 396** adaptation runs. Only a **subset** is executed until the engine cohort (Faster R-CNN, DINO) and all real sets are run.

Configs, level YAMLs, and utilities: **`phase1_model_training/`**. Experiment plan pointers: **`phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`**.

## Diagnostic and evaluation protocol

| Track | Metrics / checks |
|-------|------------------|
| **Primary** | mAP@0.5:0.95; class-specific **F1**; emphasis on **Pedestrian pivot** (~**60%+** protocol weight on pedestrian-centric behavior). |
| **Reliability floor (L3)** | Cross-validation of 2D boxes with **3D LiDAR** (e.g. **T ≥ 5** in-box points where the runbook specifies). |
| **Edge integrity** | **Canny** operator and **Chamfer** distance — flying pixels, blur, sim-specific edges. |
| **Lighting / TMO** | **HSV** value and saturation proxies for **environmental dose** of the Drago pipeline. |

## Domain gap and archival Phase 0 outputs

Fréchet Inception Distance (FID) and related diagnostics were computed during Phase 0; artifacts live under **`phase0_data_prep/results/`** and notebooks. **All active experiments** use only the **three BTL foundations** below (volume- and scale-matched). Do not introduce additional synthetic domains into the main study without revising the protocol.

## Datasets

### Synthetic — active scope (three levels)

| Level | Dataset | Role |
|-------|---------|------|
| **L1** | **Synscapes** | Visual fidelity; **7,539** images (subsampled to cap). |
| **L2** | **UrbanSyn** | Functional realism; **7,539** images (**volume reference**). |
| **L3** | **RealDriveSim** | Safety robustness; **7,539** images (subsampled to cap). |

All three are mapped to unified **3-class** labels (**Car / Pedestrian / Truck**).

### Real-world datasets

| Dataset | FID | 2D detection / BTL |
|---------|-----|---------------------|
| **BDD100K** | Yes | **Protocol-supported** (`protocol.yaml`); **not** in the locked YOLO Stage 2 forensic narrative until run artifacts exist |
| **Cityscapes** | Yes | Yes — **BTL Stage 2** (`v2.0.0` + `v2.0.0_forensic`) |
| **COCO 2017** | Yes | Yes (optional detection matrix vs BTL foundations) |
| **KITTI** | Yes | Yes — **BTL Stage 2** (`v2.1.0` + `v2.1.0_forensic`) |
| **Waymo** | As needed | **Optional** Stage 2 target when available |

## Detection models

| Model | Paradigm |
|-------|----------|
| **YOLOv8** | One-stage |
| **Faster R-CNN** | Two-stage |
| **DINO** | Transformer |

**BTL branch:** **YOLOv10-class** (CNN) is trained/evaluated under the same BTL protocol as YOLOv8 (`btl_stage1_yolov10.py`, `btl_stage2_yolo.py`). Any legacy tone-mapping notes in older docs refer to **UrbanSyn (L2)** cohort preprocessing, not a separate `postprocess_pipeline.py` path in this repo layout.

## Research phases (repository layout)

```
docs/                      Repro narrative, stage-2 plan, findings (see docs/README.md)
phase0_data_prep/          Standardization, FID, audits, COCO builds, HF scripts — COMPLETE
phase1_model_training/     BTL++ docs, configs, src/, train/ — Stage 1 + Stage 2 entrypoints
phase2_synthetic_splits/   Optional mix-ratio tooling; Stage 2 increments in docs/STAGE2_PLAN.md
phase2_generative/         L4 / generative protocol notes and scripts
requirements/              Pinned pip deps (phase1 core vs full training stack)
scripts/                   Repo maintenance (e.g. sync_ai_tooling.sh for Cursor rules)
tooling/                   Example MCP / integration stubs
Datasets/                  Local data (gitignored)
```

## Evaluation metrics (summary)

| Category | Metrics |
|----------|---------|
| Detection | mAP@0.5:0.95, per-class F1, Pedestrian pivot |
| Diagnostics | Canny/Chamfer, LiDAR consistency (L3), HSV lighting proxies |
| Domain gap (historical) | FID (`pytorch-fid`, InceptionV3 2048-d) |
| Efficiency | Training time, inference FPS (as reported per experiment) |

## Repository layout

```
Synthetic_Realism_Study/
├── docs/                     REPRO, stage-2 plan, findings, doc index (README.md)
├── phase0_data_prep/         Dataset prep, standardization audits, figures, results
├── phase1_model_training/    BTL++ protocol, configs, training scripts
├── phase2_generative/        Generative / L4 protocol and tooling
├── phase2_synthetic_splits/  Optional synthetic–real mixing utilities
├── requirements/             requirements/phase1.txt, requirements/train.txt
├── scripts/                  sync_ai_tooling.sh (generate .cursor rules from docs/AGENT_CONTEXT.md)
├── tooling/                  Example MCP JSON (e.g. GitHub)
├── docs/AGENT_CONTEXT.md     Agent guidelines (committed); optional root CLAUDE.md is gitignored
├── README.md
├── .env                      Credentials — never committed
└── .gitignore
```

Python environment (typical):

```bash
pip install -r requirements/phase1.txt
pip install -r requirements/train.txt   # after phase1; pulls torch/ultralytics stack
```

## Notebooks and local data

- Edit **`.ipynb`** files only through an editor path that updates notebook state safely (in Cursor: **`EditNotebook`**); do not rewrite notebook JSON with ad hoc scripts.
- Keep heavy annotations under **`Datasets/cache/`**; avoid Hugging Face downloads inside notebooks for routine analysis.

---

*LPIPS vs COCO val2017 produced ordering inconsistent with FID for archived comparisons; supplementary results are in `phase0_data_prep/results/lpips_results.json` — do not use LPIPS to override **Synscapes vs RealDriveSim** (or other) FID-based domain-gap claims without explicit justification.*
