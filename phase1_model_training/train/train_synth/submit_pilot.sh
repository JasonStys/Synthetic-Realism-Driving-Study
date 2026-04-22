#!/bin/bash
#SBATCH --job-name=btl_pilot
#SBATCH --partition=GPU
#SBATCH --output=pilot_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00

# Force terminal output to print in real-time
export PYTHONUNBUFFERED=1

# NCCL Stability: Disable P2P and InfiniBand if they cause hangs on shared nodes
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=1800 # 30 minutes (Prevent timeout during metric intensive mAP calc)
export NCCL_DEBUG=INFO

# ---------------------------------------------------------
# Environment Setup (Uncomment and adjust for your HPC)
# ---------------------------------------------------------
# Ensure environment starts clean
module purge
module load anaconda3/2023.09_pytorch

# Point PyTorch to a persistent user directory to bypass compute node temporary folder wipes
export TORCH_HOME="$HOME/torch_cache"
# source activate your_env_name

# source activate your_env_name

# Read architecture, level, and epochs from command line arguments
ARCH=${1:-faster_rcnn}
LEVEL=${2:-L1}
EPOCHS=${3:-20}

echo "=========================================================="
echo "Starting PILOT Run on compute node: $HOSTNAME"
echo "Architecture: $ARCH | Synthesis Level: $LEVEL"
echo "=========================================================="

# Calculate a unique port for DDP to avoid collisions on shared nodes
export MASTER_PORT=$(expr 10000 + $SLURM_JOBID % 20000)
echo "Using MASTER_PORT: $MASTER_PORT"

# Run the pilot script bridging your code with the shared data folder
# Season 2: Use torchrun to verify DDP/multi-GPU logic in pilot mode
torchrun --nproc_per_node=2 --rdzv_endpoint=localhost:$MASTER_PORT phase1_model_training/train/train_synth/synth_pilot.py \
    --arch $ARCH \
    --level $LEVEL \
    --config phase1_model_training/configs/protocol.yaml \
    --data_dir /data/users/peter337/Datasets \
    --subset_ratio 0.2

echo "Job Finished!"
