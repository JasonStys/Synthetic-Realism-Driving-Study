#!/usr/bin/env bash
# Copy completed YOLO foundation artifacts into a versioned release tree (on-disk SSOT).
#
# Usage:
#   bash phase1_model_training/scripts/snapshot_foundation_release.sh v1.0.2
#
# Reads from canonical training paths:
#   phase1_model_training/outputs/weights/
#   phase1_model_training/outputs/eval_reports/
# Writes:
#   phase1_model_training/outputs/releases/<VERSION>/{weights,eval_reports,MANIFEST.txt}

set -euo pipefail
VERSION="${1:?usage: snapshot_foundation_release.sh <version e.g. v1.0.2>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_BASE="${REPO_ROOT}/phase1_model_training/outputs"
# BTL_RUN_TAG layout: weights/v1.0.3/ and eval_reports/v1.0.3/ (preferred when present)
if [[ -d "${OUT_BASE}/weights/${VERSION}" ]]; then
  SRC_W="${OUT_BASE}/weights/${VERSION}"
  SRC_E="${OUT_BASE}/eval_reports/${VERSION}"
else
  SRC_W="${OUT_BASE}/weights"
  SRC_E="${OUT_BASE}/eval_reports"
fi
DST="${OUT_BASE}/releases/${VERSION}"

mkdir -p "${DST}/weights" "${DST}/eval_reports"

shopt -s nullglob
for f in "${SRC_W}"/yolov8_L{1,2,3}_foundation.pt \
         "${SRC_W}"/yolov10_L{1,2,3}_foundation.pt \
         "${SRC_W}"/yolov8_L{1,2,3}_best.pt \
         "${SRC_W}"/yolov10_L{1,2,3}_best.pt; do
  [[ -f "$f" ]] && cp -a "$f" "${DST}/weights/"
done
for f in "${SRC_E}"/yolov8_L{1,2,3}_summary.json \
         "${SRC_E}"/yolov10_L{1,2,3}_summary.json \
         "${SRC_E}"/yolov8_L{1,2,3}_per_image.json \
         "${SRC_E}"/yolov10_L{1,2,3}_per_image.json; do
  [[ -f "$f" ]] && cp -a "$f" "${DST}/eval_reports/"
done
for f in "${SRC_W}"/yolov8_L{1,2,3}_foundation.pt.sha256 \
         "${SRC_W}"/yolov10_L{1,2,3}_foundation.pt.sha256; do
  [[ -f "$f" ]] && cp -a "$f" "${DST}/weights/"
done

{
  echo "BTL foundation release ${VERSION}"
  echo "Created: $(date -Is)"
  echo "Host: $(hostname)"
  echo "Repo: ${REPO_ROOT}"
  echo ""
  echo "weights/:"
  ls -la "${DST}/weights" 2>/dev/null || true
  echo ""
  echo "eval_reports/:"
  ls -la "${DST}/eval_reports" 2>/dev/null || true
} > "${DST}/MANIFEST.txt"

echo "Release snapshot -> ${DST}"
echo "Review: cat ${DST}/MANIFEST.txt"
