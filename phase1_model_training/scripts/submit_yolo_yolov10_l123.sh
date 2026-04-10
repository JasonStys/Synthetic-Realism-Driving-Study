#!/usr/bin/env bash
# Submit yolov10 L1, L2, L3 only. Requires:
#   phase1_model_training/outputs/weights/pretrained/yolov10m.pt
#
# Usage: bash phase1_model_training/scripts/submit_yolo_yolov10_l123.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"
YOLOV10_PT="${REPO_ROOT}/phase1_model_training/outputs/weights/pretrained/yolov10m.pt"

if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Missing ${SBATCH_FILE}" >&2
  exit 1
fi
if [[ ! -s "${YOLOV10_PT}" ]]; then
  echo "Missing or empty YOLOv10 weights: ${YOLOV10_PT}" >&2
  echo "Copy yolov10m.pt from a machine with GitHub access, then re-run." >&2
  exit 1
fi
mkdir -p "${LOGDIR}"

submit_one() {
  local level="$1"
  sbatch \
    --job-name="btl_yolov10_${level}" \
    --output="${LOGDIR}/yolov10_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO=yolov10,BTL_LEVEL="${level}" \
    "${SBATCH_FILE}"
}

submit_one L1
submit_one L2
submit_one L3
echo "Submitted 3 yolov10 jobs. Logs -> ${LOGDIR}/"
