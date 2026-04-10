#!/bin/bash
#SBATCH --job-name=btl_train
#SBATCH --partition=GPU
#SBATCH --output=train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00

# Force terminal output to print in real-time
export PYTHONUNBUFFERED=1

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
echo "=========================================================="

# Run the full training script bridging your code with the shared data folder
python phase1_model_training/train/train_synth/synth_train.py \
    --arch $ARCH \
    --level $LEVEL \
    --epochs 100 \
    --workspace . \
    --data_dir /data/users/peter337/Datasets

echo "Job Finished!"
