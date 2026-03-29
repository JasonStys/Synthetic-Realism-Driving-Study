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

**Protocol SSOT:** [`phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`](phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md)

## Phase 0: mandatory scientific standardization (complete)

To ensure a fair comparison, all BTL cohorts were audited for parity:

| Constraint | Target |
|------------|--------|
| **Volume parity** | **7,539** images per cohort (UrbanSyn defines the cap; Synscapes and RealDriveSim are randomly subsampled). |
| **Scale alignment** | Median bounding box area **~3,632 px²** (±5% protocol band) to mitigate the simulation-to-reality **scale gap**. |
| **Statistical parity** | **Jensen–Shannon divergence (JSD) < 0.10** relative to the UrbanSyn reference (class/scale distributions). |
| **Multi-modal integrity (L3)** | Verified **four-link chain** — RGB, LiDAR (`.bin`), 3D labels, calibration — for all **7,539** L3 frames where required. |

Supporting scripts and audits live under **`phase0_data_prep/`** (notebooks, `results/*.csv`, `scripts/btl_balance_hf_slice.py`, etc.).

## Training protocol: Bridged Transfer++ (BTL++)

A **two-stage** framework isolates transferable features and separates synthetic pretraining from real adaptation.

### Stage 1 — Synthetic foundation (Phase 1, current)

- **Loop:** **100-epoch** pretraining on standardized synthetic cohorts.
- **Architectures:** **YOLOv8 / YOLOv10-class**, **Faster R-CNN**, **DINO** (see `phase1_model_training/train/` and configs).
- **Regularization:** **Mixup** is mandatory to improve discriminative power.

### The bridge — FC reinitialization

Immediately after Stage 1, the final linear classifier (the **synthetic head**) is **discarded and reinitialized** with random weights. This strips **simulation fingerprints**—patterns that do not exist in the real world—before real fine-tuning.

### Stage 2 — real adaptation (the BTL loop)

- **Loop:** Rapid adaptation on real-world data (**Cityscapes**, **KITTI**, **BDD100K**, **Waymo** as access allows).
- **Increments:** Real data is added in **10% steps** (0% → 100%) to locate the **efficiency bridge**—where synthetic priors save the most real data.
- **Experimental load:** **3 architectures × 3 foundations × 4 targets × 11 increments = 396** adaptation models (planning-level count).

Configs, level YAMLs, and utilities: **`phase1_model_training/`**. Pilot workflow: **`phase1_model_training/README.md`**.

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
| **BDD100K** | Yes | Yes |
| **Cityscapes** | Yes | Yes |
| **COCO 2017** | Yes | Yes (optional detection matrix vs BTL foundations) |
| **KITTI** | Yes | Yes — **BTL real adaptation** (2D from 3D where used) |
| **Waymo** | As needed | **Stage 2** target when available |

## Detection models

| Model | Paradigm |
|-------|----------|
| **YOLOv8** | One-stage |
| **Faster R-CNN** | Two-stage |
| **DINO** | Transformer |

**BTL branch:** **YOLOv10-class** (CNN) uses linear exposure + Lee-style transfer; **DINO / SegFormer** use Drago + Reinhard with SSIM-guided selection (`phase1_model_training/src/postprocess_pipeline.py`).

## Research phases (repository layout)

```
phase0_data_prep/          Standardization, FID, audits, COCO builds, HF scripts — COMPLETE
phase1_model_training/     BTL++ docs, configs, src/, train/ — Stage 1 + Stage 2 entrypoints
phase2_synthetic_splits/   Optional mix-ratio tooling; Stage 2 increments defined in BTL++ plan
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
├── phase0_data_prep/         Dataset prep, standardization audits, figures, results
├── phase1_model_training/    BTL++ protocol, configs, training scripts
├── phase2_synthetic_splits/  Optional synthetic–real mixing utilities
├── CLAUDE.md                 Short agent context (Claude Code / CLI)
├── requirements-phase1.txt
├── requirements-train.txt
├── .env                      Credentials — never committed
└── .gitignore
```

## Notebooks and local data

- Edit **`.ipynb`** files only through an editor path that updates notebook state safely (in Cursor: **`EditNotebook`**); do not rewrite notebook JSON with ad hoc scripts.
- Keep heavy annotations under **`Datasets/cache/`**; avoid Hugging Face downloads inside notebooks for routine analysis.

---

*LPIPS vs COCO val2017 produced ordering inconsistent with FID for archived comparisons; supplementary results are in `phase0_data_prep/results/lpips_results.json` — do not use LPIPS to override **Synscapes vs RealDriveSim** (or other) FID-based domain-gap claims without explicit justification.*
