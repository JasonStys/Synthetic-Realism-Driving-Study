#!/usr/bin/env bash
# launch_stage2.sh — Queue all Stage 2 adaptation runs
# Sequence: bridge_surgery on all 12 checkpoints, then adapt across 3 real datasets
#
# Usage:
#   bash phase1_model_training/scripts/launch_stage2.sh
#   bash phase1_model_training/scripts/launch_stage2.sh --arch yolov8 --level L2 --dataset cityscapes
#   bash phase1_model_training/scripts/launch_stage2.sh --gpus 3          # scale to 3 A5500s
#   NGPU=3 bash phase1_model_training/scripts/launch_stage2.sh            # env-var override

set -euo pipefail

WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
SURGERY_SCRIPT="phase1_model_training/train/btl_bridge_surgery.py"
ADAPT_SCRIPT="phase1_model_training/train/btl_stage2_adaptation.py"
# GPU count: flag > env var > default (2 = dual A5500 production config)
NGPU="${NGPU:-2}"
LOG_DIR="$WORKSPACE/phase1_model_training/outputs/runs"
mkdir -p "$LOG_DIR"

ARCHS=(yolov8 yolov10 faster_rcnn dino)
LEVELS=(L1 L2 L3)
DATASETS=(cityscapes kitti bdd100k)
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --arch)    ARCHS=("$2");    shift 2 ;;
        --level)   LEVELS=("$2");   shift 2 ;;
        --dataset) DATASETS=("$2"); shift 2 ;;
        --gpus)    NGPU="$2";       shift 2 ;;
        --no-wandb) EXTRA_ARGS="$EXTRA_ARGS --no-wandb"; shift ;;
        --resume)   EXTRA_ARGS="$EXTRA_ARGS --resume";   shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "================================================================"
echo "BTL Stage 2: Real-World Adaptation"
echo "Archs    : ${ARCHS[*]}"
echo "Levels   : ${LEVELS[*]}"
echo "Datasets : ${DATASETS[*]}"
echo "GPUs     : $NGPU"
echo "================================================================"

# Step 1: Bridge surgery on all required checkpoints
echo ""
echo "--- Step 1: FC Reinitialization Surgery ---"
for arch in "${ARCHS[@]}"; do
    for level in "${LEVELS[@]}"; do
        echo "  Surgery: ${arch}_${level}"
        python "$WORKSPACE/$SURGERY_SCRIPT" \
            --arch "$arch" --level "$level" --workspace "$WORKSPACE" \
            2>&1 | tee "$LOG_DIR/surgery_${arch}_${level}.log"
    done
done

# Step 2: Stage 2 adaptation loop
echo ""
echo "--- Step 2: Incremental Adaptation ---"
for arch in "${ARCHS[@]}"; do
    for level in "${LEVELS[@]}"; do
        for dataset in "${DATASETS[@]}"; do
            run_name="${arch}_${level}_${dataset}_stage2"
            log_file="$LOG_DIR/${run_name}/adapt.log"
            mkdir -p "$LOG_DIR/${run_name}"

            echo "  START: $run_name  ($(date '+%H:%M:%S'))"

            torchrun \
                --nproc_per_node=$NGPU \
                --master_port=$(( 29500 + RANDOM % 500 )) \
                "$WORKSPACE/$ADAPT_SCRIPT" \
                --arch "$arch" \
                --level "$level" \
                --real-dataset "$dataset" \
                --workspace "$WORKSPACE" \
                $EXTRA_ARGS \
                2>&1 | tee "$log_file"

            echo "  DONE: $run_name"
        done
    done
done

echo ""
echo "All Stage 2 runs complete."
echo "Weights: $WORKSPACE/phase1_model_training/outputs/weights/"
