#!/usr/bin/env bash
# Submit all six YOLO foundation jobs (v8/v10 × L1–L3) with v1.0.2–scoped logs + manifest.
#
# Artifacts are still written to the canonical dirs (outputs/weights, outputs/eval_reports).
# After all jobs complete, run:
#   bash phase1_model_training/scripts/snapshot_foundation_release.sh v1.0.2
#
# Requires: sbatch; yolov10m.pt under outputs/weights/pretrained/ (see submit_yolo_remaining_5.sh)
#
# GPU preflight: inspect queue before flooding (same idea as submit_foundation_recovery_matrix.sh)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RELEASE_TAG="v1.0.2"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo_${RELEASE_TAG}"
PRETRAINED_DIR="${REPO_ROOT}/phase1_model_training/outputs/weights/pretrained"
YOLOV10_PT="${PRETRAINED_DIR}/yolov10m.pt"
YOLOV10_URL="${BTL_YOLOV10_URL:-https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10m.pt}"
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

ensure_yolov10_weights() {
  if [[ -f "${YOLOV10_PT}" ]] && [[ -s "${YOLOV10_PT}" ]]; then
    return 0
  fi
  echo "Fetching yolov10m.pt -> ${YOLOV10_PT}" >&2
  curl -fsSL -o "${YOLOV10_PT}.part" "${YOLOV10_URL}" && mv "${YOLOV10_PT}.part" "${YOLOV10_PT}"
}

ensure_yolov10_weights || {
  echo "ERROR: Place yolov10m.pt at ${YOLOV10_PT} and re-run." >&2
  exit 1
}

submit_one() {
  local yolo="$1" level="$2"
  sbatch \
    --job-name="btl_${yolo}_${level}_${RELEASE_TAG}" \
    --output="${LOGDIR}/${yolo}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO="${yolo}",BTL_LEVEL="${level}" \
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
  echo "  \"canonical_weights_dir\": \"phase1_model_training/outputs/weights\","
  echo "  \"snapshot_after_done\": \"bash phase1_model_training/scripts/snapshot_foundation_release.sh ${RELEASE_TAG}\""
  echo "}"
} > "${MANIFEST}"

echo ""
echo "Queued 6 jobs (${RELEASE_TAG}). Manifest -> ${MANIFEST}"
echo "Logs -> ${LOGDIR}/"
echo "When all complete: bash ${SCRIPT_DIR}/snapshot_foundation_release.sh ${RELEASE_TAG}"
