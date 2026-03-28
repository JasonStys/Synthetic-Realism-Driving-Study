# BTL training runbook (YOLO / Ultralytics)

Use this when your **synthetic exports** and (optional) **KITTI real** conversion exist under `Datasets/`.

## 0. Install

```powershell
pip install -r requirements-phase1.txt
pip install -r requirements-train.txt
```

## 1. Preflight

```powershell
python phase1_model_training/scripts/preflight_training.py --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml
```

## 2. Synthetic pre-train (100 epochs, Mixup optional)

```powershell
python phase1_model_training/train/pilot_yolo.py `
  --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml `
  --epochs 100 --mixup 0.15 --name btl_synth_urbansyn
```

Checkpoint: `phase1_model_training/outputs/runs/btl_synth_urbansyn/weights/best.pt`

## 3. Bridge — re-init classification head (cv3)

```powershell
python phase1_model_training/train/fc_reinit_yolo.py `
  --weights phase1_model_training/outputs/runs/btl_synth_urbansyn/weights/best.pt `
  --out phase1_model_training/outputs/runs/btl_synth_urbansyn/weights/best_reinit.pt
```

## 4. Real data — KITTI → YOLO (3-class)

```powershell
python phase1_model_training/scripts/convert_kitti_to_yolo.py `
  --kitti-training Datasets/real/kitti/training `
  --out Datasets/cache/btl/kitti_yolo
```

## 5. Real fine-tune

```powershell
python phase1_model_training/train/finetune_real_yolo.py `
  --weights phase1_model_training/outputs/runs/btl_synth_urbansyn/weights/best_reinit.pt `
  --data Datasets/cache/btl/kitti_yolo/dataset.yaml `
  --epochs 50 --name btl_real_kitti
```

## 6. 10% real increments (protocol)

Repeat step 5 with **subset exports** of KITTI/Cityscapes (build smaller `dataset.yaml` or filter images) — not automated here.

## Troubleshooting

| Issue | Action |
|-------|--------|
| `Detect head` not found | Ultralytics version changed module names — open `fc_reinit_yolo.py` and adjust `find_detect_module`. |
| Empty val set | Ensure export scripts produced both `images/val` and `labels/val`. |
| CUDA OOM | Lower `--batch` in `pilot_yolo.py` / `finetune_real_yolo.py`. |
