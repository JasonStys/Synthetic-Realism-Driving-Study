#!/usr/bin/env bash
# Submit the five YOLO Stage-1 jobs not yet covered by a completed YOLOv8 L1 run:
#   yolov8  L2, L3
#   yolov10 L1, L2, L3
#
# Usage (from anywhere):
#   bash phase1_model_training/scripts/submit_yolo_remaining_5.sh
#
# Requires: sbatch, cluster partition/GRES match your site (edit slurm_yolo_foundation.sbatch if needed).
#
# YOLOv10: place weights at phase1_model_training/outputs/weights/pretrained/yolov10m.pt
# if compute nodes cannot reach GitHub (Ultralytics download).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"
mkdir -p "${LOGDIR}"

if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Missing ${SBATCH_FILE}" >&2
  exit 1
fi

submit_one() {
  local yolo="$1" level="$2"
  sbatch \
    --job-name="btl_${yolo}_${level}" \
    --output="${LOGDIR}/${yolo}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO="${yolo}",BTL_LEVEL="${level}" \
    "${SBATCH_FILE}"
}

submit_one yolov8 L2
submit_one yolov8 L3
submit_one yolov10 L1
submit_one yolov10 L2
submit_one yolov10 L3

echo "Submitted 5 jobs. Logs -> ${LOGDIR}/"
echo "Monitor:  squeue -u \$USER"
echo "Progress: bash ${SCRIPT_DIR}/yolo_train_status.sh"
