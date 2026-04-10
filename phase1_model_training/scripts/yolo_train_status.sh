#!/usr/bin/env bash
# Quick progress snapshot for parallel YOLO foundation logs.
# Usage: bash phase1_model_training/scripts/yolo_train_status.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/yolo"

echo "=== Slurm (your jobs) ==="
squeue -u "${USER}" 2>/dev/null | head -20 || true

shopt -s nullglob
logs=( "${LOGDIR}"/*.log )
if [[ ${#logs[@]} -eq 0 ]]; then
  echo ""
  echo "(no *.log yet under ${LOGDIR})"
  exit 0
fi

echo ""
echo "=== Errors / crash hints (last match per file) ==="
for f in "${logs[@]}"; do
  err="$(grep -E 'Error|Traceback|DistNetworkError|AssertionError|FAILED|Address already in use' "$f" 2>/dev/null | tail -1 || true)"
  if [[ -n "$err" ]]; then
    printf '%s: %s\n' "$(basename "$f")" "$err"
  fi
done

echo ""
echo "=== Latest epoch line per log ==="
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
echo "This script's epoch pattern: \\[(yolov8|yolov10)_L[123]\\] epoch"
