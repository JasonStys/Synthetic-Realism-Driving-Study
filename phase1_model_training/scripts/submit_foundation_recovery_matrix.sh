#!/usr/bin/env bash
# Submit all 12 Phase-1 foundation jobs after metric / early-stop remediation:
#   YOLOv8, YOLOv10 × L1–L3  → btl_stage1_yolov{8,10}.py
#   Faster R-CNN, DINO × L1–L3 → btl_stage1_foundation.py
#
# Requires: sbatch, YOLOv10 weights at outputs/weights/pretrained/yolov10m.pt
# Logs: phase1_model_training/logs/foundation/
#
# GPU / cluster hygiene (claim before you flood the queue):
#   1. Inspect partition load:  sinfo -p GPU -N -o "%P %a %D %t %C"
#   2. Your running jobs:       squeue -u "$USER"
#   3. Engine jobs (Faster R-CNN, DINO) need torchvision/torch.hub weights cached on
#      shared HOME *before* compute runs — compute nodes often cannot download HTTPS.
#      Place files under ~/.cache/torch/hub/checkpoints/ (see failed job logs if missing).
#
# Usage: BTL_SKIP_GPU_PREFLIGHT=1 bash ...   # skip the checks below
#        bash phase1_model_training/scripts/submit_foundation_recovery_matrix.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/foundation"
YOLO_SBATCH="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
ENGINE_SBATCH="${SCRIPT_DIR}/slurm_foundation_engine.sbatch"
PRETRAINED_DIR="${REPO_ROOT}/phase1_model_training/outputs/weights/pretrained"
YOLOV10_PT="${PRETRAINED_DIR}/yolov10m.pt"

mkdir -p "${LOGDIR}"

if [[ "${BTL_SKIP_GPU_PREFLIGHT:-0}" != "1" ]]; then
  echo "=== GPU preflight (partition + your queue) ==="
  sinfo -p GPU -N -o "%P %a %D %t %C" 2>/dev/null || echo "(sinfo unavailable)"
  echo "---"
  squeue -u "${USER}" 2>/dev/null | head -25 || true
  echo "=== end preflight ==="
  echo ""
fi

for f in "${YOLO_SBATCH}" "${ENGINE_SBATCH}"; do
  if [[ ! -f "${f}" ]]; then
    echo "Missing ${f}" >&2
    exit 1
  fi
done

if [[ ! -s "${YOLOV10_PT}" ]]; then
  echo "WARN: Missing or empty ${YOLOV10_PT} — YOLOv10 jobs may fail on compute nodes." >&2
fi

submit_yolo() {
  local yolo="$1" level="$2"
  sbatch \
    --job-name="btl_${yolo}_${level}" \
    --output="${LOGDIR}/${yolo}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO="${yolo}",BTL_LEVEL="${level}" \
    "${YOLO_SBATCH}"
}

submit_engine() {
  local arch="$1" level="$2"
  sbatch \
    --job-name="btl_${arch}_${level}" \
    --output="${LOGDIR}/${arch}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_ARCH="${arch}",BTL_LEVEL="${level}" \
    "${ENGINE_SBATCH}"
}

echo "Submitting 6 YOLO jobs..."
for lv in L1 L2 L3; do submit_yolo yolov8 "${lv}"; done
for lv in L1 L2 L3; do submit_yolo yolov10 "${lv}"; done

echo "Submitting 6 Faster R-CNN + DINO jobs..."
for lv in L1 L2 L3; do submit_engine faster_rcnn "${lv}"; done
for lv in L1 L2 L3; do submit_engine dino "${lv}"; done

echo "Queued 12 jobs. Logs -> ${LOGDIR}/"
echo "Monitor: squeue -u \$USER"
