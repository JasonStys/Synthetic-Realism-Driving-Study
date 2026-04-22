#!/bin/bash
#SBATCH --job-name=btl_overfit
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/overfit_%j.out

# Ensure the output directory exists
mkdir -p results

module purge
module load anaconda3/2023.09_pytorch

# Run the diagnostic
python phase1_model_training/train/train_synth/overfit_test.py \
    --data_dir /data/users/peter337/Datasets \
    --epochs 50 \
    "$@"
