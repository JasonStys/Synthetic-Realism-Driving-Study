#!/bin/bash
#SBATCH --partition=GPU
#SBATCH --gres=gpu:A5500:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#
# Universal foundation engine: Faster R-CNN + DINO (btl_stage1_foundation.py).
# Submit with:
#   REPO_ROOT   — absolute path to repo
#   BTL_ARCH    — faster_rcnn | dino
#   BTL_LEVEL   — L1 | L2 | L3
#
set -euo pipefail
: "${REPO_ROOT:?}"
: "${BTL_ARCH:?}"
: "${BTL_LEVEL:?}"

cd "$REPO_ROOT"

if [[ -x /cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun ]]; then
  TR=(/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun)
else
  TR=(torchrun)
fi

MASTER_PORT="${MASTER_PORT:-$((29600 + SLURM_JOB_ID % 36000))}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT
export PYTHONUNBUFFERED=1

# Pass BTL_RUN_TAG so the training head writes to a versioned subdirectory
export BTL_RUN_TAG="${BTL_RUN_TAG:-}"

exec "${TR[@]}" --nproc_per_node=2 \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  phase1_model_training/train/btl_stage1_foundation.py \
  --arch "${BTL_ARCH}" --level "${BTL_LEVEL}" --workspace . --no-wandb
