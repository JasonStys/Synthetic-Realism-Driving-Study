#!/bin/bash
#SBATCH --job-name=btl_train
#SBATCH --partition=GPU
#SBATCH --output=train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH --time=48:00:00

# Force terminal output to print in real-time
export PYTHONUNBUFFERED=1

# NCCL Stability: Disable P2P and InfiniBand if they cause hangs on shared nodes
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=1800 # 30 minutes (Safe buffer for production mAP aggregation)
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

# Read architecture and level from command line arguments
# Defaults to faster_rcnn and L1 if not provided
ARCH=${1:-faster_rcnn}
LEVEL=${2:-L1}

echo "=========================================================="
echo "Starting FULL TRAINING Run on compute node: $HOSTNAME"
echo "Architecture: $ARCH | Synthesis Level: $LEVEL"
echo "Using 2 GPUs via torchrun"
echo "=========================================================="

# Calculate a unique port for DDP to avoid collisions on shared nodes
export MASTER_PORT=$(expr 10000 + $SLURM_JOBID % 20000)
echo "Using MASTER_PORT: $MASTER_PORT"

# Run the full training script bridging your code with the shared data folder
torchrun --nproc_per_node=2 --rdzv_endpoint=localhost:$MASTER_PORT phase1_model_training/train/train_synth/synth_train.py \
    --arch $ARCH \
    --level $LEVEL \
    --config phase1_model_training/configs/protocol.yaml \
    --epochs 100 \
    --data_dir /data/users/peter337/Datasets

echo "Job Finished!"
