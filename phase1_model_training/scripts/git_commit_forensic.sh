#!/usr/bin/env bash
set -euo pipefail
cd /home/peter337/projects/Synthetic-Realism-Study

echo "=== git status (before) ==="
git status --short

echo ""
echo "=== staging ==="
git add phase1_model_training/train/btl_stage2_forensic_eval.py
git add phase1_model_training/scripts/rebuild_forensic_master.py
git add phase1_model_training/scripts/git_commit_forensic.sh
git add "phase1_model_training/outputs/eval_reports/v2.0.0_forensic/"
git add "phase1_model_training/logs/stage2_v2.0.0/"

git status --short

echo ""
echo "=== committing ==="
git commit -m "feat(forensic): single-GPU re-eval suite + authoritative bridge curves (v2.0.0_forensic)

Recovers scientifically valid Efficiency Bridge curves after the DDP/torchmetrics
synchronisation failure that produced identical metric logs during Stage 2 training.

Key results (Cityscapes val, BTLMetrics non-distributed, job 109227):
  - yolov8  L1/L2/L3:  mAP50:95 0->0.217, Efficiency Bridge at 50% of train set (~1488 images)
  - yolov10 L1/L2/L3:  mAP50:95 0->0.192, Efficiency Bridge at 60% of train set (~1785 images)
  - KITTI cross-dataset: plateaus at 10% (yolov8=0.067, yolov10=0.022 mAP50:95)
  - Foundation level effect (L1/L2/L3) erased by FC reinit + data dominance within 10%
  - Localisation ratio declines 4.8->1.84 (yolov8) as simulation fingerprints wash out

Added: btl_stage2_forensic_eval.py, rebuild_forensic_master.py, 12 per-run forensic JSONs,
       forensic_master.json, Stage 2 v2.0.0 training logs (109179-109184, 109199-109204)" || echo "COMMIT FAILED (possibly nothing to commit)"

echo ""
echo "=== pushing ==="
git push origin stage2-adaptation

echo ""
echo "=== git log (last 5) ==="
git log --oneline -5

echo "=== DONE ==="
