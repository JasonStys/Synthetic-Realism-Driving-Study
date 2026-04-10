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
# YOLOv10: weights must exist at phase1_model_training/outputs/weights/pretrained/yolov10m.pt
# before the job starts (compute nodes often cannot download from GitHub).
# This script tries to curl that file from the submit/login host when missing.
#
# Environment:
#   SKIP_YOLOV8_L2=1  — do not submit yolov8 L2 (e.g. that job is already running).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"
PRETRAINED_DIR="${REPO_ROOT}/phase1_model_training/outputs/weights/pretrained"
YOLOV10_PT="${PRETRAINED_DIR}/yolov10m.pt"
YOLOV10_URL="${BTL_YOLOV10_URL:-https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10m.pt}"
mkdir -p "${LOGDIR}" "${PRETRAINED_DIR}"

if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Missing ${SBATCH_FILE}" >&2
  exit 1
fi

ensure_yolov10_weights() {
  if [[ -f "${YOLOV10_PT}" ]] && [[ -s "${YOLOV10_PT}" ]]; then
    return 0
  fi
  echo "Fetching yolov10m.pt (submit host) -> ${YOLOV10_PT}" >&2
  if curl -fsSL -o "${YOLOV10_PT}.part" "${YOLOV10_URL}" && mv "${YOLOV10_PT}.part" "${YOLOV10_PT}"; then
    echo "OK: ${YOLOV10_PT}" >&2
    return 0
  fi
  rm -f "${YOLOV10_PT}.part"
  echo "ERROR: Could not download YOLOv10 weights." >&2
  echo "  Place file manually: ${YOLOV10_PT}" >&2
  echo "  Or set BTL_YOLOV10_URL to a reachable mirror and re-run." >&2
  echo "  Then run: bash ${SCRIPT_DIR}/submit_yolo_yolov10_l123.sh" >&2
  return 1
}

YOLOV10_OK=0
if ensure_yolov10_weights; then
  YOLOV10_OK=1
fi

submit_one() {
  local yolo="$1" level="$2"
  sbatch \
    --job-name="btl_${yolo}_${level}" \
    --output="${LOGDIR}/${yolo}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO="${yolo}",BTL_LEVEL="${level}" \
    "${SBATCH_FILE}"
}

if [[ "${SKIP_YOLOV8_L2:-0}" == "1" ]]; then
  echo "SKIP_YOLOV8_L2=1 — not submitting yolov8 L2 (already running or intentional)." >&2
else
  submit_one yolov8 L2
fi
submit_one yolov8 L3
if [[ "${YOLOV10_OK}" == "1" ]]; then
  submit_one yolov10 L1
  submit_one yolov10 L2
  submit_one yolov10 L3
else
  echo "Skipping 3 YOLOv10 jobs (no ${YOLOV10_PT}). After placing weights, run:" >&2
  echo "  bash ${SCRIPT_DIR}/submit_yolo_yolov10_l123.sh" >&2
fi

echo "Submit batch finished. Logs -> ${LOGDIR}/"
echo "Monitor:  squeue -u \$USER"
echo "Progress: bash ${SCRIPT_DIR}/yolo_train_status.sh"
