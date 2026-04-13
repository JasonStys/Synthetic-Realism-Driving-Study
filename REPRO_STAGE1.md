# BTL++ Stage 1 Synthetic Foundation — Reproducibility Bundle

This document captures everything required to reproduce the six Stage 1 foundation checkpoints exactly as trained on the dual RTX A5500 cluster.

---

## Git Provenance

| Item | Value |
|------|-------|
| Branch | `yolo-training-models` |
| Authoritative commit | `d67f2ba110e047e6dda0badb9386c4e2b25498ba` |
| Remote | `https://github.com/evanpetersen919/Synthetic-Realism-Study` |

To reproduce from a clean clone:

```bash
git clone https://github.com/evanpetersen919/Synthetic-Realism-Study.git
cd Synthetic-Realism-Study
git checkout d67f2ba110e047e6dda0badb9386c4e2b25498ba
```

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
| Detection cap | 300 (BTLMetrics max_detection_thresholds) |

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
# L1 — Synscapes (requires resume; original run was SIGTERM-killed at epoch 18)
torchrun --nproc_per_node=2 \
  phase1_model_training/train/btl_stage1_yolov8.py \
  --level L1 \
  --workspace <WORKSPACE> \
  --resume phase1_model_training/outputs/weights/yolov8_L1_best.pt \
  --no-wandb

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
| `yolov8_L1` | Stopped at epoch 18, resumed | SIGTERM walltime kill on HPC; not early stopping (`early_stopped=false`). Resumed from `yolov8_L1_best.pt`. |
| All L3 runs | `mAP50_95_rgb_raw` / `mAP50_95_lidar_penalized` absent from existing summaries | These dual metrics were added at commit `d67f2ba`. Re-run `--eval-export-only` to backfill if needed. |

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

All six runs must pass the following before Stage 2 adaptation is authorized:

- [ ] `yolov8_L1` resume completed (100 epochs total)
- [ ] All 6 foundation weights verified via SHA-256 sidecar
- [ ] Real-world baseline logged to MLflow `Stage1_Real_Baseline`
- [ ] Smoke test exits 0 on target HPC node
- [ ] `pedestrian_pivot_ok` gate noted (expected FAIL at Stage 1; gate enforced at Stage 2)
