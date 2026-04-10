#!/bin/bash
#SBATCH --partition=GPU
#SBATCH --gres=gpu:A5500:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#
# Submit with environment (see submit_yolo_remaining_5.sh):
#   BTL_YOLO   = yolov8 | yolov10
#   BTL_LEVEL  = L1 | L2 | L3
#   REPO_ROOT  = absolute path to Synthetic-Realism-Study
#
set -euo pipefail
: "${REPO_ROOT:?}"
: "${BTL_YOLO:?}"
: "${BTL_LEVEL:?}"

cd "$REPO_ROOT"

if [[ -x /cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun ]]; then
  TR=(/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun)
else
  TR=(torchrun)
fi

# Each Slurm job must use its own port; parallel jobs default to 29500 → "Address already in use".
MASTER_PORT="${MASTER_PORT:-$((29600 + SLURM_JOB_ID % 36000))}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT

export PYTHONUNBUFFERED=1
exec "${TR[@]}" --nproc_per_node=2 \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  phase1_model_training/train/btl_stage1_${BTL_YOLO}.py \
  --level "${BTL_LEVEL}" --workspace . --no-wandb
