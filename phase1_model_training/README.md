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
```

Add `phase1_model_training` to `PYTHONPATH` when importing `src`:

```bash
# PowerShell (repo root)
$env:PYTHONPATH = "$PWD\phase1_model_training"
python -c "from src.class_mapping import CANONICAL_NAMES; print(CANONICAL_NAMES)"
```

## Training scripts

Training entrypoints (YOLO / DINO / SegFormer) should be added under `train/` as you wire detectors; postprocess and logging modules above are shared utilities.
