#!/usr/bin/env bash
# Resume yolov8_L1 from yolov8_L1_best.pt after SIGTERM / incomplete final save.
#
# Before submitting:
#   1) Claim GPU capacity:  squeue -u "$USER" -p GPU
#      Wait until you are not over-subscribed vs. policy (this job uses 2× A5500).
#   2) Optional interactive hold:  salloc --partition=GPU --gres=gpu:A5500:2 ...
#      then run torchrun by hand if you prefer not to batch.
#
# This script moves stale eval + foundation + TensorBoard artifacts aside so the
# new run can write clean replacements; yolov8_L1_best.pt and epoch checkpoints stay.
#
# Usage:
#   bash phase1_model_training/scripts/submit_yolov8_l1_resume.sh
#
# Env:
#   BTL_SKIP_GPU_CHECK=1  — do not prompt when other GPU jobs are queued/running
#   BTL_SKIP_BACKUP=1    — do not move files to .backup_yolov8_L1_* (not recommended)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/slurm_yolo_foundation.sbatch"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"
WEIGHTS="${REPO_ROOT}/phase1_model_training/outputs/weights"
EVAL="${REPO_ROOT}/phase1_model_training/outputs/eval_reports"
RUNS="${REPO_ROOT}/phase1_model_training/outputs/runs/yolov8_L1"
RESUME_CKPT="${WEIGHTS}/yolov8_L1_best.pt"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_ROOT="${REPO_ROOT}/phase1_model_training/outputs/.backup_yolov8_L1_${STAMP}"

if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Missing ${SBATCH_FILE}" >&2
  exit 1
fi
if [[ ! -f "${RESUME_CKPT}" ]]; then
  echo "Cannot resume: missing ${RESUME_CKPT}" >&2
  exit 1
fi

if [[ "${BTL_SKIP_GPU_CHECK:-0}" != "1" ]]; then
  echo "── Your GPU jobs (partition GPU) ──"
  squeue -u "${USER}" -p GPU 2>/dev/null || squeue -u "${USER}" || true
  echo ""
  if [[ -t 0 ]]; then
    read -r -p "Submit 2×GPU yolov8 L1 resume now? [y/N] " ans
    if [[ ! "${ans}" =~ ^[yY] ]]; then
      echo "Aborted."
      exit 0
    fi
  else
    echo "Non-interactive shell: set BTL_SKIP_GPU_CHECK=1 after reviewing the queue, then re-run." >&2
    exit 1
  fi
fi

if [[ "${BTL_SKIP_BACKUP:-0}" != "1" ]]; then
  mkdir -p "${BACKUP_ROOT}/eval_reports" "${BACKUP_ROOT}/weights" "${BACKUP_ROOT}/runs"
  for f in \
    "${EVAL}/yolov8_L1_summary.json" \
    "${EVAL}/yolov8_L1_per_image.json"
  do
    if [[ -e "$f" ]]; then
      echo "Backup: $f"
      mv "$f" "${BACKUP_ROOT}/eval_reports/"
    fi
  done
  for f in \
    "${WEIGHTS}/yolov8_L1_foundation.pt" \
    "${WEIGHTS}/yolov8_L1_foundation.sha256"
  do
    if [[ -e "$f" ]]; then
      echo "Backup: $f"
      mv "$f" "${BACKUP_ROOT}/weights/"
    fi
  done
  if [[ -d "${RUNS}" ]] && [[ -n "$(ls -A "${RUNS}" 2>/dev/null)" ]]; then
    echo "Backup TensorBoard: ${RUNS} -> ${BACKUP_ROOT}/runs/yolov8_L1"
    mv "${RUNS}" "${BACKUP_ROOT}/runs/yolov8_L1"
  fi
  echo "Artifacts backed up under: ${BACKUP_ROOT}"
else
  echo "BTL_SKIP_BACKUP=1 — not moving stale files (eval/foundation may be confusing)."
fi

mkdir -p "${LOGDIR}"

JOB_ID="$(
  sbatch --parsable \
    --job-name="btl_yolov8_L1_resume" \
    --output="${LOGDIR}/yolov8_L1_resume_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}",BTL_YOLO=yolov8,BTL_LEVEL=L1,BTL_RESUME="${RESUME_CKPT}" \
    "${SBATCH_FILE}"
)"

echo "Submitted job ${JOB_ID}"
echo "Log: ${LOGDIR}/yolov8_L1_resume_${JOB_ID}.log"
echo "Monitor: squeue -u ${USER}"
echo "Resume checkpoint: ${RESUME_CKPT}"
