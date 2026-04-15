#!/usr/bin/env bash
# submit_stage2_v2.0.0.sh
# Submit 6 Stage 2 incremental adaptation jobs (YOLOv8 + YOLOv10 × L1/L2/L3)
# on Cityscapes real-world training data.
#
# Each job runs 11 increments (0–100%, 10% steps) × 10 epochs = 110 fine-tuning
# epochs from the bridged v1.0.3 foundation checkpoint.
#
# Outputs per job:
#   phase1_model_training/outputs/weights/v2.0.0/{arch}_{level}_cityscapes_adapted_{pct:03d}pct.pt
#   phase1_model_training/outputs/eval_reports/v2.0.0/{arch}_{level}_cityscapes_stage2_bridge.json
#   MLflow experiment: btl_phase1_foundation_stage2
#
# Usage:
#   bash phase1_model_training/scripts/submit_stage2_v2.0.0.sh [--resume]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_TAG="v2.0.0"
DATASET="cityscapes"
RELEASE_DIR="${REPO_ROOT}/phase1_model_training/outputs/releases/v1.0.3/weights"
LOG_DIR="${REPO_ROOT}/phase1_model_training/logs/stage2_${RUN_TAG}"
ADAPT_SCRIPT="${REPO_ROOT}/phase1_model_training/train/btl_stage2_yolo.py"
PYTHON="/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python"
TORCHRUN="/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun"

[[ ! -x "${PYTHON}" ]]   && PYTHON=python
[[ ! -x "${TORCHRUN}" ]] && TORCHRUN=torchrun

EXTRA_ARGS=""
if [[ "${1:-}" == "--resume" ]]; then
    EXTRA_ARGS="--resume"
    echo "Resume mode enabled."
fi

mkdir -p "${LOG_DIR}"

# ── Preflight ─────────────────────────────────────────────────────────────────
echo "=== BTL++ Stage 2 Preflight (${RUN_TAG}, ${DATASET}) ==="

# Check bridged checkpoints
for arch in yolov8 yolov10; do
    for level in L1 L2 L3; do
        wf="${RELEASE_DIR}/${arch}_${level}_bridged_init.pt"
        if [[ ! -f "${wf}" ]]; then
            echo "ERROR: bridged checkpoint not found: ${wf}"
            echo "Run: python btl_bridge_surgery.py --arch ${arch} --level ${level} --workspace ${REPO_ROOT}"
            exit 1
        fi
        echo "  [OK] ${arch}_${level}_bridged_init.pt"
    done
done

# Check train COCO JSON
for ds in "${DATASET}"; do
    tj="${REPO_ROOT}/Datasets/real/${ds}/train_coco.json"
    vj="${REPO_ROOT}/Datasets/real/${ds}/val_coco.json"
    if [[ ! -f "${tj}" ]] || [[ ! -f "${vj}" ]]; then
        echo "ERROR: COCO JSONs missing for ${ds}. Run:"
        echo "  python prepare_real_val_coco.py --workspace ${REPO_ROOT} --split both"
        exit 1
    fi
    echo "  [OK] ${ds} train_coco.json + val_coco.json"
done
echo "Preflight passed."
echo ""

# ── Submit ────────────────────────────────────────────────────────────────────
declare -A JOB_IDS
for arch in yolov8 yolov10; do
    for level in L1 L2 L3; do
        JOB_NAME="s2_${arch}_${level}_${RUN_TAG}"
        LOG_OUT="${LOG_DIR}/${arch}_${level}_%j.log"
        MASTER_PORT=$((29600 + RANDOM % 3000))

        JID=$(sbatch --parsable \
            --job-name="${JOB_NAME}" \
            --partition=GPU \
            --gres=gpu:A5500:2 \
            --cpus-per-task=16 \
            --mem=64G \
            --time=08:00:00 \
            --output="${LOG_OUT}" \
            --wrap="
set -euo pipefail
export PYTHONUNBUFFERED=1
export BTL_RUN_TAG=${RUN_TAG}
export MASTER_PORT=${MASTER_PORT}
cd ${REPO_ROOT}
TORCHRUN=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/torchrun
[[ ! -x \"\${TORCHRUN}\" ]] && TORCHRUN=torchrun
echo '=== Stage 2: ${arch}_${level} (${DATASET}) ==='
\${TORCHRUN} --nproc_per_node=2 --master_port=\${MASTER_PORT} \
    ${ADAPT_SCRIPT} \
    --arch ${arch} \
    --level ${level} \
    --dataset ${DATASET} \
    --workspace ${REPO_ROOT} \
    --release-weights-dir ${RELEASE_DIR} \
    --no-wandb \
    ${EXTRA_ARGS}
echo '=== DONE: ${arch}_${level} ==='
")
        JOB_IDS["${arch}_${level}"]="${JID}"
        echo "Submitted ${arch}_${level} (Cityscapes) -> job ${JID}"
    done
done

echo ""
echo "=== Stage 2 submission complete ==="
echo "Monitor: squeue -u \$USER -o '%.10i %.30j %.8T %.12M'"
echo "Progress: tail -f ${LOG_DIR}/<arch>_<level>_<jobid>.log"
echo ""
echo "Expected: ~4–6 hrs per job (11 increments × 10 epochs × 2 GPUs)"
echo ""
echo "Job map:"
for key in "${!JOB_IDS[@]}"; do
    echo "  ${key}  -> ${JOB_IDS[$key]}"
done

# Write manifest
MANIFEST_DIR="${REPO_ROOT}/phase1_model_training/outputs/releases/${RUN_TAG}"
mkdir -p "${MANIFEST_DIR}"
python3 -c "
import json, datetime
d = {
    'submitted_utc': datetime.datetime.utcnow().isoformat(),
    'run_tag': '${RUN_TAG}',
    'dataset': '${DATASET}',
    'mlflow_experiment': 'btl_phase1_foundation_stage2',
    'increments': list(range(0, 101, 10)),
    'epochs_per_increment': 10,
    'lr': 1e-3,
    'note': 'Stage 2 incremental adaptation from bridged v1.0.3 YOLO checkpoints'
}
print(json.dumps(d, indent=2))
" > "${MANIFEST_DIR}/stage2_submit_manifest.json"
echo "Manifest -> ${MANIFEST_DIR}/stage2_submit_manifest.json"
