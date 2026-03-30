#!/usr/bin/env bash
# launch_all.sh — Queue all 12 Phase 1 foundation runs (4 archs x 3 levels)
# Dual RTX A5500 (2x24GB). Runs sequentially to avoid VRAM contention.
#
# Usage:
#   bash phase1_model_training/scripts/launch_all.sh              # all 12
#   bash phase1_model_training/scripts/launch_all.sh --arch yolov8 --level L2   # single
#   bash phase1_model_training/scripts/launch_all.sh --no-wandb   # skip W&B

set -euo pipefail

WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
TRAIN_SCRIPT="phase1_model_training/train/btl_stage1_foundation.py"
NGPU=2
LOG_DIR="$WORKSPACE/phase1_model_training/outputs/runs"
mkdir -p "$LOG_DIR"

ARCHS=(yolov8 yolov10 faster_rcnn dino)
LEVELS=(L1 L2 L3)
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --arch)     ARCHS=("$2");    shift 2 ;;
        --level)    LEVELS=("$2");   shift 2 ;;
        --no-wandb) EXTRA_ARGS="--no-wandb"; shift ;;
        --resume)   RESUME_PATH="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

run_experiment() {
    local arch=$1
    local level=$2
    local run_name="${arch}_${level}"
    local log_file="$LOG_DIR/${run_name}/train.log"
    mkdir -p "$LOG_DIR/${run_name}"

    echo "================================================================"
    echo "  START: $run_name  ($(date '+%H:%M:%S'))"
    echo "  Log  : $log_file"
    echo "================================================================"

    torchrun \
        --nproc_per_node=$NGPU \
        --master_port=$(( 29500 + RANDOM % 500 )) \
        "$WORKSPACE/$TRAIN_SCRIPT" \
        --arch   "$arch" \
        --level  "$level" \
        --workspace "$WORKSPACE" \
        ${RESUME_PATH:+--resume "$RESUME_PATH"} \
        $EXTRA_ARGS \
        2>&1 | tee "$log_file"

    echo "  DONE: $run_name -> outputs/weights/${arch}_${level}_foundation.pt"
    echo ""
}

echo "BTL Phase 1: Synthetic Foundation"
echo "Architectures : ${ARCHS[*]}"
echo "Levels        : ${LEVELS[*]}"
echo "GPUs          : $NGPU"
echo ""

for arch in "${ARCHS[@]}"; do
    for level in "${LEVELS[@]}"; do
        run_experiment "$arch" "$level"
    done
done

echo "All Phase 1 runs complete."
echo "Weights: $WORKSPACE/phase1_model_training/outputs/weights/"
ls "$WORKSPACE/phase1_model_training/outputs/weights/" 2>/dev/null || true
