#!/bin/bash
#SBATCH --job-name=btl_pilot
#SBATCH --partition=GPU
#SBATCH --output=pilot_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00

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
echo "Starting PILOT Run on compute node: $HOSTNAME"
echo "Architecture: $ARCH | Synthesis Level: $LEVEL"
echo "=========================================================="

# Run the pilot script bridging your code with the shared data folder
python phase1_model_training/train/train_synth/synth_pilot.py \
    --arch $ARCH \
    --level $LEVEL \
    --subset_ratio 0.1 \
    --epochs 10 \
    --workspace . \
    --data_dir /data/users/peter337/Datasets

echo "Job Finished!"
