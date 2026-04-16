#!/usr/bin/env bash
# submit_dsi_stage.sh
#
# Slurm submission for DSI S* token optimisation.
# Prerequisite: install_phase2_deps.sh completed; SD v1.5 cached locally.
#
# Runtime estimate: ~2–3 h on single RTX A5500 (3000 steps, batch 4, 512²)
# Output: phase2_generative/outputs/dsi_token/S_star.pt
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOGDIR="${REPO_ROOT}/phase1_model_training/logs/dsi_stage"
mkdir -p "${LOGDIR}"

# Verify Phase 2 Python deps before submitting
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python -c "
import diffusers, transformers, nltk
" 2>&1 || {
    echo "ERROR: Phase 2 deps missing. Run:"
    echo "  bash phase1_model_training/scripts/install_phase2_deps.sh"
    exit 1
}

# Verify SD v1.5 cached
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python -c "
import os, pathlib
cache = pathlib.Path.home() / '.cache' / 'huggingface' / 'hub'
model_dir = cache / 'models--runwayml--stable-diffusion-v1-5'
if not model_dir.is_dir():
    raise FileNotFoundError(f'SD v1.5 not cached at {model_dir}. See install_phase2_deps.sh for transfer instructions.')
print(f'SD v1.5 cache: {model_dir}')
" || exit 1

JOB_ID=$(sbatch --parsable \
    --partition=GPU \
    --gres=gpu:A5500:1 \
    --cpus-per-task=8 \
    --mem=32G \
    --time=4:00:00 \
    --job-name=btl_dsi_S_star \
    --output="${LOGDIR}/dsi_%j.log" \
    --export=ALL,REPO_ROOT="${REPO_ROOT}" \
    --wrap="
cd '${REPO_ROOT}'
export PYTHONUNBUFFERED=1
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python \
    phase2_generative/scripts/dsi_style_token_optimization.py \
    --config phase2_generative/configs/dsi_config.yaml \
    --workspace .
")
echo "Submitted DSI S* optimisation: job ${JOB_ID}"
echo "Log: ${LOGDIR}/dsi_${JOB_ID}.log"
echo "Output: ${REPO_ROOT}/phase2_generative/outputs/dsi_token/S_star.pt"
echo ""
echo "After completion, submit L4 generation:"
echo "  bash phase1_model_training/scripts/submit_l4_generation.sh"
