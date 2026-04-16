#!/usr/bin/env bash
# submit_stage1_variant_e.sh
#
# Submit 4 Variant E Stage 1 foundation training jobs (YOLOv8/v10 × L3 level,
# COCO override = joint L3+L4 manifest, run-tag = v3.0.0).
#
# Only YOLOv8 and YOLOv10 are submitted here (engine cohort Faster R-CNN/DINO
# requires precached backbone weights — see offline_weight_cache.sh).
# Add faster_rcnn and dino to ARCHS once weights are available.
#
# Prerequisites:
#   1. merge_l3_l4_coco.py completed → joint manifest exists
#   2. v1.0.3 YOLO foundation weights present (for bridge surgery)
#
# Usage:
#   bash phase1_model_training/scripts/submit_stage1_variant_e.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RUN_TAG="v3.0.0"
LEVEL="L3"          # Variant E is always built on the L3 (RealDriveSim) physics foundation
ARCHS=(yolov8 yolov10)
JOINT_COCO="${REPO_ROOT}/Datasets/cache/btl/phase0_final/joint_l3_l4/train_coco.json"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/stage1_${RUN_TAG}"
SBATCH_FILE="${SCRIPT_DIR}/slurm_foundation_engine.sbatch"

mkdir -p "${LOGDIR}"

# Verify joint COCO manifest exists
if [[ ! -f "${JOINT_COCO}" ]]; then
    echo "ERROR: joint L3+L4 COCO manifest not found:"
    echo "  ${JOINT_COCO}"
    echo "Run: python phase1_model_training/scripts/merge_l3_l4_coco.py --workspace ."
    exit 1
fi

echo "=== Submitting Variant E Stage 1 foundation (${RUN_TAG}) ==="
echo "  COCO manifest : ${JOINT_COCO}"
echo "  Level         : ${LEVEL}"
echo "  Archs         : ${ARCHS[*]}"
echo ""

JOB_IDS=()
for arch in "${ARCHS[@]}"; do
    JOB_ID=$(sbatch --parsable \
        --partition=GPU \
        --gres=gpu:A5500:2 \
        --cpus-per-task=16 \
        --mem=64G \
        --time=24:00:00 \
        --job-name="btl_${arch}_${LEVEL}_${RUN_TAG}" \
        --output="${LOGDIR}/${arch}_${LEVEL}_%j.log" \
        --export=ALL,REPO_ROOT="${REPO_ROOT}" \
        --wrap="
cd '${REPO_ROOT}'
export PYTHONUNBUFFERED=1
MASTER_PORT=\$((29600 + SLURM_JOB_ID % 36000))
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun \
    --nproc_per_node=2 \
    --master_addr=127.0.0.1 \
    --master_port=\${MASTER_PORT} \
    phase1_model_training/train/btl_stage1_foundation.py \
    --arch ${arch} --level ${LEVEL} --workspace . --no-wandb \
    --coco-override '${JOINT_COCO}' \
    --run-tag '${RUN_TAG}'
")
    echo "  Submitted ${arch}_${LEVEL}: job ${JOB_ID}"
    JOB_IDS+=("${JOB_ID}")
done

echo ""
echo "All ${#JOB_IDS[@]} Variant E Stage 1 jobs queued. Run tag: ${RUN_TAG}"
echo "Logs: ${LOGDIR}/"
echo ""
echo "After completion, run bridge surgery + Stage 2 adaptation:"
echo "  bash phase1_model_training/scripts/submit_stage2_variant_e.sh"
