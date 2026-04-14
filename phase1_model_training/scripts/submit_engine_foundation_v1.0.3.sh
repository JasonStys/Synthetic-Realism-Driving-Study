#!/usr/bin/env bash
# Submit 6 engine foundation jobs (Faster R-CNN + DINO × L1–L3) for v1.0.3.
#
# IMPORTANT: Run precache_engine_weights.py on the login node FIRST to ensure
# all model weights are in ~/.cache/torch/ before compute nodes try to load them.
#
#   conda activate realism_study
#   python phase1_model_training/scripts/precache_engine_weights.py
#   bash phase1_model_training/scripts/submit_engine_foundation_v1.0.3.sh
#
# Artifacts:
#   Weights  → outputs/weights/v1.0.3/{arch}_{level}_foundation.pt
#   Summaries→ outputs/eval_reports/v1.0.3/{arch}_{level}_summary.json

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RELEASE_TAG="v1.0.3"
SBATCH_FILE="${SCRIPT_DIR}/slurm_foundation_engine.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/engine_${RELEASE_TAG}"
RELEASE_DIR="${REPO_ROOT}/phase1_model_training/outputs/releases/${RELEASE_TAG}"

mkdir -p "${LOGDIR}" "${RELEASE_DIR}"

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

# Verify weights are pre-cached (no internet on compute nodes)
TORCH_CACHE="${HOME}/.cache/torch/hub/checkpoints"
echo "Verifying pre-cached weights in ${TORCH_CACHE} …"
RCNN_OK=0; DINO_OK=0
for f in "${TORCH_CACHE}"/*.pth "${TORCH_CACHE}"/*.pt 2>/dev/null; do
  [[ -f "$f" ]] || continue
  fname="$(basename "$f")"
  [[ "${fname}" == *"fasterrcnn"* || "${fname}" == *"resnet50"* ]] && RCNN_OK=1
  [[ "${fname}" == *"dino"* ]] && DINO_OK=1
done
if [[ "${RCNN_OK}" -eq 0 || "${DINO_OK}" -eq 0 ]]; then
  echo ""
  echo "WARNING: Pre-cached weights not detected in ${TORCH_CACHE}."
  echo "Run on login node first:"
  echo "  conda activate realism_study"
  echo "  python ${SCRIPT_DIR}/precache_engine_weights.py"
  echo ""
  if [[ "${BTL_FORCE_SUBMIT:-0}" != "1" ]]; then
    echo "Set BTL_FORCE_SUBMIT=1 to override this guard and submit anyway." >&2
    exit 1
  fi
fi

submit_engine() {
  local arch="$1" level="$2"
  sbatch \
    --job-name="btl_${arch}_${level}_${RELEASE_TAG}" \
    --output="${LOGDIR}/${arch}_${level}_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_ARCH="${arch}",BTL_LEVEL="${level}",BTL_RUN_TAG="${RELEASE_TAG}" \
    "${SBATCH_FILE}"
}

JOB_IDS=()
for lv in L1 L2 L3; do
  out=$(submit_engine faster_rcnn "${lv}")
  echo "${out}"
  JOB_IDS+=("${out##* }")
done
for lv in L1 L2 L3; do
  out=$(submit_engine dino "${lv}")
  echo "${out}"
  JOB_IDS+=("${out##* }")
done

MANIFEST="${RELEASE_DIR}/submit_engine_manifest.json"
IDS_CSV=$(printf '%s,' "${JOB_IDS[@]}" | sed 's/,$//')
{
  echo "{"
  echo "  \"release\": \"${RELEASE_TAG}\","
  echo "  \"cohort\": \"engine (faster_rcnn + dino)\","
  echo "  \"submitted_utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\","
  echo "  \"log_directory\": \"${LOGDIR}\","
  echo "  \"slurm_job_ids\": [${IDS_CSV}],"
  echo "  \"weights_dir\": \"phase1_model_training/outputs/weights/${RELEASE_TAG}\","
  echo "  \"eval_reports_dir\": \"phase1_model_training/outputs/eval_reports/${RELEASE_TAG}\""
  echo "}"
} > "${MANIFEST}"

echo ""
echo "Queued 6 engine jobs (${RELEASE_TAG}). Manifest -> ${MANIFEST}"
echo "Logs -> ${LOGDIR}/"
