#!/usr/bin/env bash
# Single-GPU forensic re-eval for KITTI-native Stage 2 weights (v2.1.0).
# Resolves AMP/telemetry drift vs DDP training logs; writes eval_reports/v2.1.0_forensic/

set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${REPO}/phase1_model_training/logs/forensic_v2.1.0"
mkdir -p "$LOG_DIR"

sbatch --job-name="forensic_v2.1.0" \
    --partition=GPU \
    --gres=gpu:A5500:1 \
    --cpus-per-task=8 \
    --mem=32G \
    --time=06:00:00 \
    --output="${LOG_DIR}/forensic_%j.log" \
    --wrap="
set -euo pipefail
export PYTHONUNBUFFERED=1
cd ${REPO}
PY=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python
[[ ! -x \"\$PY\" ]] && PY=python3
\$PY phase1_model_training/train/btl_stage2_forensic_eval.py \\
    --workspace ${REPO} \\
    --run-tag v2.1.0 \\
    --checkpoint-dataset kitti \\
    --dataset both
echo DONE
"
