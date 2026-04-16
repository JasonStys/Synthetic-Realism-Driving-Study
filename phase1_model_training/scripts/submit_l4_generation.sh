#!/usr/bin/env bash
# submit_l4_generation.sh
#
# Slurm job: generate the L4 Generative Cohort via SD v1.5 + DSI S* token
# and auto-annotate with Grounding DINO (3-class BTL).
#
# Prerequisites:
#   1. install_phase2_deps.sh completed
#   2. submit_dsi_stage.sh completed (S_star.pt exists)
#   3. SD v1.5 weights cached at ~/.cache/huggingface/hub/
#
# Output:
#   Datasets/synthetic/GenerativeL4/images/   (~7539 PNG files)
#   Datasets/cache/btl/phase0_final/generative_l4/train_coco.json
#
# Runtime estimate: ~6–10 h on single RTX A5500 (7539 images × 50 steps)
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/l4_generation"
mkdir -p "${LOGDIR}"

SSTAR="${REPO_ROOT}/phase2_generative/outputs/dsi_token/S_star.pt"
if [[ ! -f "${SSTAR}" ]]; then
    echo "ERROR: S_star.pt not found at ${SSTAR}"
    echo "Run submit_dsi_stage.sh first."
    exit 1
fi

JOB_ID=$(sbatch --parsable \
    --partition=GPU \
    --gres=gpu:A5500:1 \
    --cpus-per-task=8 \
    --mem=48G \
    --time=12:00:00 \
    --job-name=btl_l4_gen \
    --output="${LOGDIR}/l4_gen_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}" \
    --wrap="
cd '${REPO_ROOT}'
export PYTHONUNBUFFERED=1
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python \
    phase2_generative/scripts/l4_generate_cohort.py \
    --config phase2_generative/configs/l4_generation.yaml \
    --workspace . \
    --s-star-path phase2_generative/outputs/dsi_token/S_star.pt
")
echo "Submitted L4 generation job: ${JOB_ID}"
echo "Log: ${LOGDIR}/l4_gen_${JOB_ID}.log"
echo "Expected output: Datasets/cache/btl/phase0_final/generative_l4/train_coco.json"
echo ""
echo "After completion, merge L3 + L4 manifests:"
echo "  python phase1_model_training/scripts/merge_l3_l4_coco.py --workspace ."
echo "Then submit Variant E foundation training:"
echo "  bash phase1_model_training/scripts/submit_stage1_variant_e.sh"
