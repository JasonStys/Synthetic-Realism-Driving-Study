#!/usr/bin/env bash
# submit_stage2_v2.1.0_kitti.sh
# BTL++ Stage 2 — KITTI Adaptation Track (v2.1.0)
#
# Runs the 11-increment ladder (0–100%) on KITTI train for all 6 YOLO runs.
# Bridges from releases/v1.0.3/weights/*_bridged_init.pt (same as v2.0.0).
# Objective: measure the domain-specific Efficiency Bridge on KITTI and
# determine if the 50-60% constant from Cityscapes is architecture-universal.
#
# Usage (from repo root):
#   bash phase1_model_training/scripts/submit_stage2_v2.1.0_kitti.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python
RUN_TAG=v2.1.0
DATASET=kitti
LOG_DIR="${REPO_ROOT}/phase1_model_training/logs/stage2_${RUN_TAG}"
RELEASE_WEIGHTS="${REPO_ROOT}/phase1_model_training/outputs/releases/v1.0.3/weights"
TRAIN_JSON="${REPO_ROOT}/Datasets/real/kitti/train_coco.json"
VAL_JSON="${REPO_ROOT}/Datasets/real/kitti/val_coco.json"

mkdir -p "${LOG_DIR}"

echo "═══════════════════════════════════════════════════════════════"
echo "BTL++ Stage 2  KITTI Adaptation  run_tag=${RUN_TAG}"
echo "Repo root   : ${REPO_ROOT}"
echo "Log dir     : ${LOG_DIR}"
echo "═══════════════════════════════════════════════════════════════"

# ── Preflight ──────────────────────────────────────────────────────────────
echo ""
echo "Preflight checks..."
missing=0
for ARCH in yolov8 yolov10; do
    for LEVEL in L1 L2 L3; do
        W="${RELEASE_WEIGHTS}/${ARCH}_${LEVEL}_bridged_init.pt"
        if [[ ! -f "$W" ]]; then
            echo "  MISSING bridged weight: $W"
            missing=$((missing + 1))
        fi
    done
done
if [[ ! -f "$TRAIN_JSON" ]]; then
    echo "  MISSING: ${TRAIN_JSON}"
    echo "  Run: python phase1_model_training/scripts/prepare_real_val_coco.py --dataset kitti --split both --workspace ${REPO_ROOT}"
    missing=$((missing + 1))
fi
if [[ ! -f "$VAL_JSON" ]]; then
    echo "  MISSING: ${VAL_JSON}"
    missing=$((missing + 1))
fi
if [[ $missing -gt 0 ]]; then
    echo "Preflight FAILED: $missing missing file(s). Aborting."
    exit 1
fi
echo "Preflight OK — 6 bridged weights + KITTI train/val JSONs present"

# ── Submit jobs ────────────────────────────────────────────────────────────
declare -A JOBS
echo ""
echo "Submitting 6 Slurm jobs..."

for ARCH in yolov8 yolov10; do
    for LEVEL in L1 L2 L3; do
        JOB_NAME="s2_${ARCH}_${LEVEL}_kitti_${RUN_TAG}"
        LOG_FILE="${LOG_DIR}/${ARCH}_${LEVEL}_%j.log"

        MASTER_PORT=$((29700 + RANDOM % 2000))
        JID=$(sbatch --parsable \
            --job-name="${JOB_NAME}" \
            --partition=GPU \
            --gres=gpu:A5500:2 \
            --cpus-per-task=16 \
            --mem=64G \
            --time=08:00:00 \
            --output="${LOG_FILE}" \
            --wrap="
set -euo pipefail
export PYTHONUNBUFFERED=1
export BTL_RUN_TAG=${RUN_TAG}
export MASTER_PORT=${MASTER_PORT}
echo '=== BTL Stage 2 KITTI ${ARCH} ${LEVEL} run_tag=${RUN_TAG} ==='
cd ${REPO_ROOT}
TORCHRUN=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun
[[ ! -x \"\${TORCHRUN}\" ]] && TORCHRUN=torchrun
\${TORCHRUN} --nproc_per_node=2 --master_port=\${MASTER_PORT} \
    phase1_model_training/train/btl_stage2_yolo.py \
    --arch ${ARCH} \
    --level ${LEVEL} \
    --dataset ${DATASET} \
    --workspace ${REPO_ROOT} \
    --release-weights-dir ${RELEASE_WEIGHTS} \
    --no-wandb
echo '=== DONE: ${ARCH} ${LEVEL} ==='
")
        JOBS["${ARCH}_${LEVEL}"]=${JID}
        echo "  Submitted ${ARCH}_${LEVEL}: job ${JID}"
    done
done

# ── Manifest ───────────────────────────────────────────────────────────────
MANIFEST="${REPO_ROOT}/phase1_model_training/logs/stage2_${RUN_TAG}/submit_manifest.json"
python3 - <<PYEOF
import json, datetime
jobs = {
$(for key in "${!JOBS[@]}"; do echo "    '${key}': ${JOBS[$key]},"; done)
}
manifest = {
    "run_tag": "${RUN_TAG}",
    "dataset": "${DATASET}",
    "submitted_utc": datetime.datetime.utcnow().isoformat() + "Z",
    "jobs": jobs,
    "purpose": "KITTI domain-specific Efficiency Bridge — does the 50-60% constant from Cityscapes hold?",
}
with open("${MANIFEST}", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"Manifest -> ${MANIFEST}")
PYEOF

echo ""
echo "Monitor:"
echo "  squeue -u \$USER -o '%.10i %.35j %.8T %.12M'"
echo "  tail -f ${LOG_DIR}/${ARCH}_L2_*.log"
echo ""
echo "All 6 KITTI jobs submitted. Run tag: ${RUN_TAG}"
