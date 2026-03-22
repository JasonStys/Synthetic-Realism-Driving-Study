# Phase 1 — BTL model training

This phase implements the **Bridged Transfer Learning (BTL)** ablation aligned with **`docs/BTL_EXPERIMENT_PLAN.md`**.

## Quick links

| Item | Path |
|------|------|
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
pip install ultralytics   # for pilot YOLO training only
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

**5. Next steps**

- Real fine-tune (KITTI/Cityscapes) + **FC reinit** (manual step in Ultralytics or load weights and re-init head).
- **L1/L3:** run `sample_unified_volume.py` for Synscapes / RealDriveSim, then add export scripts analogous to `export_urbansyn_yolo.py` or adapt labels.
- **Transformer branch:** use MMDetection/DINO trainer + `postprocess_pipeline.py` in the dataloader.

## Training scripts

| Script | Role |
|--------|------|
| `scripts/verify_btl_data.py` | Sanity checks on UrbanSyn |
| `scripts/export_urbansyn_yolo.py` | UrbanSyn → YOLO format |
| `train/pilot_yolo.py` | Ultralytics YOLO pilot pretrain |

DINO / SegFormer entrypoints can mirror `pilot_yolo.py` once a dataset export exists for those frameworks.
