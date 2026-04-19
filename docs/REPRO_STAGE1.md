# BTL++ Stage 1 Synthetic Foundation — Reproducibility Bundle

> **Scope (locked 2026-04-14):** Stage 1 consists of **6 YOLO runs only** — YOLOv8 and
> YOLOv10 × L1 (Synscapes) / L2 (UrbanSyn) / L3 (RealDriveSim).
> Faster R-CNN and DINO are **explicitly out of scope** for this phase and will not be
> reproduced here. Stage 2 baselines against these 6 runs only.

This document captures everything required to reproduce the six Stage 1 foundation checkpoints exactly as trained on the dual RTX A5500 cluster.

---

## Git Provenance

| Item | Value |
|------|-------|
| Branch | `yolo-training-models` |
| Authoritative commit | `035ff1e8276897553e894c7a96268570cf64821b` |
| Forensic audit commit | `385ea50` (v1.0.3 forensic diagnostic suite D1–D4) |
| Remote | `https://github.com/evanpetersen919/Synthetic-Realism-Study` |
| **Frozen release** | `phase1_model_training/outputs/releases/v1.0.3/` (12 weights + 12 eval JSONs + MANIFEST.txt — snapshotted 2026-04-14) |

To reproduce from a clean clone:

```bash
git clone https://github.com/evanpetersen919/Synthetic-Realism-Study.git
cd Synthetic-Realism-Study
git checkout 035ff1e8276897553e894c7a96268570cf64821b
```

### v1.0.3 recovery launch (Slurm)

Six fresh YOLO foundation jobs with corrected per-class metric serialization, submitted from the post-fix commit via `phase1_model_training/scripts/submit_yolo_foundation_v1.0.3.sh`:

**Authoritative batch (full redo, 2026-04-14):** prior v1.0.3 weights/eval/logs were moved to `phase1_model_training/outputs/.backup_v1.0.3_redo_20260414_143943Z/` on disk (not in git); the paths below are the active release again.

| Job ID | Model | Level | Output subdir |
|--------|-------|-------|---------------|
| 109026 | YOLOv8 | L1 | `outputs/weights/v1.0.3/` |
| 109027 | YOLOv8 | L2 | `outputs/weights/v1.0.3/` |
| 109028 | YOLOv8 | L3 | `outputs/weights/v1.0.3/` |
| 109029 | YOLOv10 | L1 | `outputs/weights/v1.0.3/` |
| 109030 | YOLOv10 | L2 | `outputs/weights/v1.0.3/` |
| 109031 | YOLOv10 | L3 | `outputs/weights/v1.0.3/` |

Superseded batch (2026-04-13, archived as above): job IDs 109014–109019 completed successfully; redo was requested to replace on-disk training artifacts with a fresh run.

Fixes applied in this batch:
- `metrics.py`: Dual `MeanAveragePrecision` instances — `metric_5095` (COCO defaults) for valid global mAP50:95, `metric_50` (iou=[0.5]) for per-class AP@50 and F1.
- `_write_run_summary_json`: `pedestrian_pivot_ok` re-derived from `F1_pedestrian` at write-time (defensive guard).
- `lidar_projection.lidar_verification_stats`: `.get()` guards for `n_total`/`n_verified`.
- `BTL_RUN_TAG=v1.0.3`: Artifacts isolated under `outputs/weights/v1.0.3/` and `outputs/eval_reports/v1.0.3/`.

---

### Full six-run retrain (Slurm, 2026-04-12)

Six fresh foundation jobs (no `--resume`) were submitted from this commit on the dual A5500 partition via `phase1_model_training/scripts/slurm_yolo_foundation.sbatch`:

| Job ID | Model | Level |
|--------|-------|-------|
| 108885 | YOLOv8 | L1 |
| 108886 | YOLOv8 | L2 |
| 108887 | YOLOv8 | L3 |
| 108888 | YOLOv10 | L1 |
| 108889 | YOLOv10 | L2 |
| 108890 | YOLOv10 | L3 |

Logs: `phase1_model_training/logs/yolo/{yolov8,yolov10}_{L1,L2,L3}_<jobid>.log` (Slurm stdout under that tree is **gitignored**; path pattern is what matters for repro.)

Prior weights and eval JSON for these runs were copied to `phase1_model_training/outputs/.backup_retrain_20260412_193337_035ff1e/` before submission.

---

## Python Environment

```
Python         3.11.9
torch          2.5.1+cu121    # CUDA 12.1 build
torchvision    0.20.1+cu121
torchmetrics   1.9.0
ultralytics    8.4.31
webdataset     1.0.2
mlflow         3.10.1
wandb          0.25.1
PyYAML         (standard ultralytics dep)
Pillow         (standard)
numpy          (standard)
```

Install with:
```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install torchmetrics==1.9.0 ultralytics==8.4.31 webdataset==1.0.2 mlflow==3.10.1 wandb==0.25.1
```

---

## Hardware

| Resource | Spec |
|----------|------|
| GPUs | 2× NVIDIA RTX A5500 |
| VRAM | 24 GB per GPU (48 GB total) |
| CUDA | 12.1 |
| DDP backend | NCCL |

---

## Protocol Constants (non-negotiable)

All constants are locked in `phase1_model_training/configs/protocol.yaml` and hard-coded at module level in each execution head.

| Parameter | Value |
|-----------|-------|
| Epochs | 100 |
| Warmup | 10 epochs linear warmup |
| Scheduler | Cosine annealing after warmup |
| Optimizer | SGD, lr=0.01, momentum=0.9, Nesterov=True |
| Weight decay | 5e-4 |
| Batch (per GPU) | 8 |
| Gradient accum | 4 steps |
| Virtual batch | 64 (8 × 2 GPUs × 4 accum) |
| AMP | Float16 GradScaler |
| Mixup α | 0.2 (mandatory, unconditional) |
| Early stop | patience=15 epochs |
| NaN strikes | 3 (emergency checkpoint each strike) |
| Image size | 1024×768 (H×W) |
| Classes | 3 (car=0, pedestrian=1, truck=2) |
| Cohort volume | 7,539 images per level |
| Val split | 10% held-out by fixed seed=42 shard partition |
| Detection cap | 100 (COCO default max_detection_thresholds — 300 caused torchmetrics to return -1 for all per-class metrics; fixed in v1.0.3) |

---

## Data Shard Versions

| Level | Cohort | HuggingFace glob |
|-------|--------|-----------------|
| L1 | Synscapes | `data/btl_synscapes_7539/shard-*.tar` |
| L2 | UrbanSyn | `data/btl_urbansyn_7539/shard-*.tar` |
| L3 | RealDriveSim | `data/btl_realdrivesim_7539/shard-*.tar` |

HuggingFace dataset: `evanpetersen919/synthetic-realism-study`

Local shard cache (HPC): `Datasets/cache/btl/phase0_final/{cohort_name}/shard-*.tar`

---

## Exact torchrun Commands

All six runs were launched from the repo root. Substitute `<WORKSPACE>` with the absolute path to the repo root on the cluster.

### YOLOv8

```bash
# L1 — Synscapes (fresh from Ultralytics pretrained; use --resume only to continue an interrupted run)
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov8.py \
  --level L1 \
  --workspace <WORKSPACE>

# L2 — UrbanSyn
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov8.py \
  --level L2 \
  --workspace <WORKSPACE>

# L3 — RealDriveSim
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov8.py \
  --level L3 \
  --workspace <WORKSPACE>
```

### YOLOv10

```bash
# L1 — Synscapes
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov10.py \
  --level L1 \
  --workspace <WORKSPACE>

# L2 — UrbanSyn
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov10.py \
  --level L2 \
  --workspace <WORKSPACE>

# L3 — RealDriveSim
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov10.py \
  --level L3 \
  --workspace <WORKSPACE>
```

---

## Checkpoint Integrity

Each foundation `.pt` ships with a SHA-256 sidecar file (`.sha256`) written at save time. Verify before Stage 2 FC Reinit:

```bash
# Example: verify yolov8_L2_foundation.pt
sha256sum -c phase1_model_training/outputs/weights/yolov8_L2_foundation.pt.sha256
```

Foundation weight paths:
```
phase1_model_training/outputs/weights/yolov8_L1_foundation.pt
phase1_model_training/outputs/weights/yolov8_L2_foundation.pt
phase1_model_training/outputs/weights/yolov8_L3_foundation.pt
phase1_model_training/outputs/weights/yolov10_L1_foundation.pt
phase1_model_training/outputs/weights/yolov10_L2_foundation.pt
phase1_model_training/outputs/weights/yolov10_L3_foundation.pt
```

> **Note:** Weights are **not** tracked in git (`.gitignore` shields `phase1_model_training/outputs/`). Retrieve from HPC via `scp` or the download scripts in `phase1_model_training/scripts/`.

---

## Experiment Tracking

| System | Location |
|--------|----------|
| MLflow | `mlflow/` (local file store, gitignored) |
| W&B | Project `btl_phase1_foundation` on wandb.ai |
| TensorBoard | `phase1_model_training/outputs/runs/` (gitignored) |

MLflow experiment name: `btl_phase1_foundation`
Real-world baseline experiment: `Stage1_Real_Baseline`

---

## Known Run Deviations

| Run | Deviation | Explanation |
|-----|-----------|-------------|
| `yolov8_L1` (legacy, pre–2026-04-12) | SIGTERM mid-run, then resumed | Older HPC jobs were killed before epoch budget; training continued with `--resume` from `yolov8_L1_best.pt`. The 2026-04-12 six-job batch is a **fresh** L1–L3 repro from commit `035ff1e` (no resume). |
| L3 summaries predating `d67f2ba` | Dual val metrics missing | `mAP50_95_rgb_raw` / `mAP50_95_lidar_penalized` were added at `d67f2ba`. Re-run `--eval-export-only` on old checkpoints to backfill if needed. |
| v1.0.2 summaries | `AP50_*` / `F1_*` all zero | Root cause: `max_detection_thresholds=[1,10,300]` in `BTLMetrics` caused torchmetrics `map_per_class` to return −1 for all classes. Global `mAP50_95` = `mAP50` (fallback). Fixed in v1.0.3 (`metrics.py` dual-metric objects). v1.0.2 weights are scientifically valid (loss/mAP50 correct); per-class reporting was wrong. |

---

## Smoke Test

Run before any new training to verify the code paths are intact:

```bash
cd <WORKSPACE>
python phase1_model_training/train/ci_smoke_test.py
```

Expected output: `5/5 passed`

---

## Stage 2 Gate

All conditions must be met before Stage 2 adaptation is authorized:

- [x] All six v1.0.3 YOLO foundation runs completed (100-epoch budget or early stop per protocol)
- [x] `AP50_*` and `F1_*` are non-zero in `summary_metrics_at_best_checkpoint` (verified post-metrics.py fix)
- [x] All 6 foundation weights snapshotted in `outputs/releases/v1.0.3/weights/`
- [x] Smoke test exits `5/5 passed` on target HPC node
- [x] `pedestrian_pivot_ok` gate noted in audit notebook (expected FAIL at Stage 1; gate enforced at Stage 2)
- [x] Forensic diagnostic suite (D1–D4) executed and exported to `results/plots/v1.0.3/forensic_*.png`
- [x] Real-world baseline logged to MLflow `Stage1_Real_Baseline` (see `STAGE2_PLAN.md` §4–§5, jobs 109173–109178)
- [x] L3 bus/taxonomy decision documented in `STAGE2_PLAN.md` §1.1 (Option C default — interpret L3 Car vs `v1.0.3` deltas)
- [x] Stage 2 pass/fail gates defined in `STAGE2_PLAN.md` §2

> **Scope note:** Faster R-CNN + DINO are out of scope for Stage 1. Stage 2 compares against
> the 6 YOLO foundation runs only.
