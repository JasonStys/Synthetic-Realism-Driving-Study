#!/bin/bash
# check_hpc_env.sh

echo "=== WEIGHTS DIRECTORY CHECK ==="
WEIGHTS_DIR="phase1_model_training/train/train_synth/weights"
if [ -d "$WEIGHTS_DIR" ]; then
    echo "Weights directory found at: $WEIGHTS_DIR"
    ls -lh "$WEIGHTS_DIR"
else
    echo "ERROR: Weights directory NOT FOUND at $WEIGHTS_DIR"
fi

echo -e "\n=== SEARCHING FOR COMMON WEIGHT SPOTS ==="
find . -maxdepth 4 -name "*.pth" -o -name "*.pt" | grep -v "results"

echo -e "\n=== PYTHON ENVIRONMENT CHECK ==="
python --version
pip list | grep -E "torch|torchvision|lightning|torchmetrics|webdataset"

echo -e "\n=== GPU CHECK ==="
nvidia-smi -L
