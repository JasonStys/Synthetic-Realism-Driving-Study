#!/usr/bin/env bash
# Quick progress snapshot for parallel YOLO foundation logs.
# Usage: bash phase1_model_training/scripts/yolo_train_status.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"

echo "=== Slurm (your jobs) ==="
squeue -u "${USER}" 2>/dev/null | head -20 || true

echo ""
echo "=== Latest epoch line per log (under ${LOGDIR}) ==="
shopt -s nullglob
logs=( "${LOGDIR}"/*.log )
if [[ ${#logs[@]} -eq 0 ]]; then
  echo "(no *.log yet — run submit_yolo_remaining_5.sh or training first)"
  exit 0
fi

for f in "${logs[@]}"; do
  base="$(basename "$f")"
  last_epoch="$(grep -E '\[(yolov8|yolov10)_L[123]\] epoch' "$f" 2>/dev/null | tail -1 || true)"
  if [[ -n "${last_epoch}" ]]; then
    printf '%-42s %s\n' "${base}" "${last_epoch}"
  else
    tail -1 "$f" | awk -v n="$base" '{printf "%-42s %s\n", n, $0}'
  fi
done

echo ""
echo "Follow one log:  tail -f ${LOGDIR}/yolov8_L2_<JOBID>.log"
echo "Filter epochs:   grep epoch ${LOGDIR}/*.log | tail -20"
