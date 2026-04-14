#!/usr/bin/env bash
# Submit all six YOLO foundation jobs (v8/v10 × L1–L3) for the v1.0.3 release.
#
# Key changes vs v1.0.2:
#   - BTL_RUN_TAG=v1.0.3  → weights land in outputs/weights/v1.0.3/
#                          → summaries land in outputs/eval_reports/v1.0.3/
#   - Metrics fix: dual MeanAveragePrecision objects (metrics.py v1.0.3) give
#     correct AP50_* / F1_* / pedestrian_pivot_ok in summary JSON.
#   - pedestrian_pivot_ok is always re-derived from stored F1_pedestrian at
#     summary-write time (defensive consistency guard).
#
# After all jobs complete, run:
#   bash phase1_model_training/scripts/snapshot_foundation_release.sh v1.0.3
#
# Requires: sbatch; yolov8m.pt + yolov10m.pt under outputs/weights/pretrained/

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RELEASE_TAG="v1.0.3"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo_${RELEASE_TAG}"
PRETRAINED_DIR="${REPO_ROOT}/phase1_model_training/outputs/weights/pretrained"
YOLOV10_PT="${PRETRAINED_DIR}/yolov10m.pt"
YOLOV8_PT="${PRETRAINED_DIR}/yolov8m.pt"
YOLOV10_URL="${BTL_YOLOV10_URL:-https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10m.pt}"
YOLOV8_URL="${BTL_YOLOV8_URL:-https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt}"
RELEASE_DIR="${REPO_ROOT}/phase1_model_training/outputs/releases/${RELEASE_TAG}"

mkdir -p "${LOGDIR}" "${PRETRAINED_DIR}" "${RELEASE_DIR}"

if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Missing ${SBATCH_FILE}" >&2
  exit 1
fi

if [[ "${BTL_SKIP_GPU_PREFLIGHT:-0}" != "1" ]]; then
  echo "=== GPU preflight ==="
  sinfo -p GPU -N -o "%P %a %D %t %C" 2>/dev/null || true
  squeue -u "${USER}" 2>/dev/null | head -20 || true
  echo "====================="
fi

_ensure_weight() {
  local pt_path="$1" url="$2" name="$3"
  if [[ -f "${pt_path}" ]] && [[ -s "${pt_path}" ]]; then
    echo "${name} already cached at ${pt_path}"
    return 0
  fi
  echo "Fetching ${name} -> ${pt_path}" >&2
  curl -fsSL -o "${pt_path}.part" "${url}" && mv "${pt_path}.part" "${pt_path}"
}

_ensure_weight "${YOLOV8_PT}"  "${YOLOV8_URL}"  "yolov8m.pt"
_ensure_weight "${YOLOV10_PT}" "${YOLOV10_URL}" "yolov10m.pt"

submit_one() {
  local yolo="$1" level="$2"
  sbatch \
    --job-name="btl_${yolo}_${level}_${RELEASE_TAG}" \
    --output="${LOGDIR}/${yolo}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO="${yolo}",BTL_LEVEL="${level}",BTL_RUN_TAG="${RELEASE_TAG}" \
    "${SBATCH_FILE}"
}

JOB_IDS=()
for lv in L1 L2 L3; do
  out=$(submit_one yolov8 "${lv}")
  echo "${out}"
  JOB_IDS+=("${out##* }")
done
for lv in L1 L2 L3; do
  out=$(submit_one yolov10 "${lv}")
  echo "${out}"
  JOB_IDS+=("${out##* }")
done

MANIFEST="${RELEASE_DIR}/submit_manifest.json"
IDS_CSV=$(printf '%s,' "${JOB_IDS[@]}" | sed 's/,$//')
{
  echo "{"
  echo "  \"release\": \"${RELEASE_TAG}\","
  echo "  \"submitted_utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\","
  echo "  \"log_directory\": \"${LOGDIR}\","
  echo "  \"slurm_job_ids\": [${IDS_CSV}],"
  echo "  \"weights_dir\": \"phase1_model_training/outputs/weights/${RELEASE_TAG}\","
  echo "  \"eval_reports_dir\": \"phase1_model_training/outputs/eval_reports/${RELEASE_TAG}\","
  echo "  \"snapshot_after_done\": \"bash phase1_model_training/scripts/snapshot_foundation_release.sh ${RELEASE_TAG}\""
  echo "}"
} > "${MANIFEST}"

echo ""
echo "Queued 6 jobs (${RELEASE_TAG}). Manifest -> ${MANIFEST}"
echo "Logs -> ${LOGDIR}/"
echo "Weights -> ${REPO_ROOT}/phase1_model_training/outputs/weights/${RELEASE_TAG}/"
echo "When all complete: bash ${SCRIPT_DIR}/snapshot_foundation_release.sh ${RELEASE_TAG}"
