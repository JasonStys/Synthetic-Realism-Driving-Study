#!/usr/bin/env bash
# submit_stage2_variant_e.sh
#
# Stage 2 adaptation for Variant E (joint L3+L4 foundation weights).
# Mirrors submit_stage2_v2.1.0_kitti.sh but uses run-tag v3.0.0 and
# evaluates on BOTH Cityscapes and KITTI for full bridge comparison.
#
# Prerequisites:
#   1. submit_stage1_variant_e.sh completed → outputs/weights/v3.0.0/
#   2. btl_bridge_surgery.py run on v3.0.0 weights (creates _bridged_init.pt)
#
# Usage:
#   bash phase1_model_training/scripts/submit_stage2_variant_e.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RUN_TAG="v3.0.0"
ARCHS=(yolov8 yolov10)
LEVELS=(L1 L2 L3)
DATASET="kitti"     # Primary bridge target; matches v2.1.0 for direct comparison
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/stage2_${RUN_TAG}"
mkdir -p "${LOGDIR}"

echo "=== Variant E Stage 2 Adaptation (${RUN_TAG}) ==="

# Bridge surgery: reinitialise FC heads of v3.0.0 foundation weights
SURGERY_SCRIPT="${REPO_ROOT}/phase1_model_training/train/btl_bridge_surgery.py"
if [[ -f "${SURGERY_SCRIPT}" ]]; then
    echo "Running bridge surgery on v3.0.0 weights …"
    /cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python \
        "${SURGERY_SCRIPT}" --run-tag "${RUN_TAG}" --workspace "${REPO_ROOT}" 2>&1 \
        || { echo "Bridge surgery failed. Check logs and re-run manually."; exit 1; }
    echo "Bridge surgery done."
fi

JOB_IDS=()
for arch in "${ARCHS[@]}"; do
    for level in "${LEVELS[@]}"; do
        JOB_ID=$(sbatch --parsable \
            --partition=GPU \
            --gres=gpu:A5500:1 \
            --cpus-per-task=8 \
            --mem=32G \
            --time=8:00:00 \
            --job-name="btl_s2_${arch}_${level}_${RUN_TAG}" \
            --output="${LOGDIR}/${arch}_${level}_%j.log" \
            --export=ALL,REPO_ROOT="${REPO_ROOT}" \
            --wrap="
cd '${REPO_ROOT}'
export PYTHONUNBUFFERED=1
MASTER_PORT=\$((29600 + SLURM_JOB_ID % 36000))
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun \
    --nproc_per_node=1 \
    --master_addr=127.0.0.1 \
    --master_port=\${MASTER_PORT} \
    phase1_model_training/train/btl_stage2_yolo.py \
    --arch ${arch} --level ${level} --dataset ${DATASET} \
    --run-tag '${RUN_TAG}' --workspace '${REPO_ROOT}'
")
        echo "  Submitted ${arch}_${level}: job ${JOB_ID}"
        JOB_IDS+=("${JOB_ID}")
    done
done

echo ""
echo "${#JOB_IDS[@]} Stage 2 Variant E jobs queued."
echo "Logs: ${LOGDIR}/"
echo ""
echo "After all complete, run forensic evaluation:"
echo "  sbatch --wrap=\"python phase1_model_training/train/btl_stage2_forensic_eval.py \\"
echo "      --run-tag ${RUN_TAG} --checkpoint-dataset kitti --dataset both --workspace .\""
