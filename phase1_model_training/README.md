# Phase 1 — BTL model training

This phase implements the **Bridged Transfer Learning (BTL)** ablation aligned with **`docs/BTL_EXPERIMENT_PLAN.md`**.

## Quick links

| Item | Path |
|------|------|
| **Training runbook (step-by-step)** | **`docs/BTL_TRAINING_RUNBOOK.md`** |
| **Where data lives / 7.5k & splits** | **`docs/DATASETS_AND_SPLITS.md`** |
| Full protocol | `docs/BTL_EXPERIMENT_PLAN.md` |
| Volume / scale constants | `configs/protocol_constants.yaml` |
| L1 / L2 / L3 | `configs/levels/` |
| 3-class mapping | `src/class_mapping.py` |
| Drago / Reinhard / Lee pipelines | `src/postprocess_pipeline.py` |
| Logging + FC reinit alerts | `src/logging_metrics.py` |
| Median bbox scale checks | `src/bbox_stats.py` |

## Uniform sampling (7539 images)

From repo root:

```bash
python phase0_data_prep/scripts/sample_unified_volume.py --help
```

## Dependencies

```bash
pip install -r requirements-phase1.txt
pip install -r requirements-train.txt   # torch + ultralytics (from repo root)
```

Add `phase1_model_training` to `PYTHONPATH` when importing `src`:

```powershell
# PowerShell (repo root)
$env:PYTHONPATH = "$PWD\phase1_model_training"
python -c "from src.class_mapping import CANONICAL_NAMES; print(CANONICAL_NAMES)"
```

## What to run now (UrbanSyn pilot)

**1. Data on disk** — download UrbanSyn (if needed):

```bash
python phase0_data_prep/preprocessing/download_urbansyn.py
```

**2. Verify pairing + median bbox area** (scale target ~3632 px² in `protocol_constants.yaml`):

```bash
python phase1_model_training/scripts/verify_btl_data.py
```

**3. Export YOLO dataset** (3-class labels, train/val split):

```bash
python phase1_model_training/scripts/export_urbansyn_yolo.py ^
  --urbansyn-root Datasets/synthetic/UrbanSyn ^
  --out Datasets/cache/btl/urbansyn_yolo
```

Outputs `dataset.yaml` + `images/{train,val}` + `labels/{train,val}` under `--out` (under `Datasets/` → gitignored).

**4. Pilot train** (100 epochs, optional Mixup):

```bash
pip install ultralytics
python phase1_model_training/train/pilot_yolo.py --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml --mixup 0.15
```

Weights and logs go to **`phase1_model_training/outputs/runs/`** (gitignored).

**5. Synscapes / RealDriveSim (COCO caches)**

Needs `Datasets/cache/synscapes_train_coco.json` or `realdrivesim_train_coco.json` plus images under `Datasets/synthetic/Synscapes` or `RealDriveSim` (Phase 0 layout).

**7539 + manifest** (match UrbanSyn volume):

```powershell
python phase0_data_prep/scripts/sample_unified_volume.py synscapes `
  --images-dir Datasets/synthetic/Synscapes/images `
  --out Datasets/cache/btl/manifests/synscapes_7539

python phase1_model_training/scripts/export_coco_yolo.py --preset synscapes `
  --manifest Datasets/cache/btl/manifests/synscapes_7539/manifest_synscapes_n7539_seed42.csv `
  --out Datasets/cache/btl/synscapes_yolo
```

Use `--preset realdrivesim` and your RealDriveSim image directory + manifest for L3.

**Without manifest** (random subset with valid boxes):

```powershell
python phase1_model_training/scripts/export_coco_yolo.py --preset synscapes --max-images 7539 `
  --out Datasets/cache/btl/synscapes_yolo
```

**6. Next steps**

- Real fine-tune (KITTI/Cityscapes) + **FC reinit** (manual step in Ultralytics or load weights and re-init head).
- **Transformer branch:** MMDetection/DINO + `postprocess_pipeline.py` in the dataloader.

## Training scripts

| Script | Role |
|--------|------|
| `scripts/preflight_training.py` | Torch/CUDA + `dataset.yaml` sanity check |
| `scripts/verify_btl_data.py` | Sanity checks on UrbanSyn |
| `scripts/export_urbansyn_yolo.py` | UrbanSyn → YOLO format |
| `scripts/export_coco_yolo.py` | Synscapes / RealDriveSim (COCO JSON) → YOLO |
| `scripts/convert_kitti_to_yolo.py` | KITTI `training/` → YOLO (real fine-tune) |
| `src/yolo_export.py` | Shared bbox → YOLO line helpers |
| `train/pilot_yolo.py` | Synthetic pretrain (100 ep default) |
| `train/fc_reinit_yolo.py` | Bridge: re-init Detect `cv3` (cls head) |
| `train/finetune_real_yolo.py` | Real fine-tune after bridge |

**End-to-end order:** see **`docs/BTL_TRAINING_RUNBOOK.md`**.

DINO / SegFormer: use MMDet + `postprocess_pipeline.py` in the dataloader (not covered here).
