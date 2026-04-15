#!/usr/bin/env bash
# submit_real_baseline_v1.0.3.sh
# Submit 6 zero-shot real-world evaluation jobs for the frozen v1.0.3 foundation
# checkpoints.  Evaluates each checkpoint on Cityscapes-val + KITTI-val-1k
# and logs results to MLflow experiment "Stage1_Real_Baseline".
#
# Usage:
#   bash phase1_model_training/scripts/submit_real_baseline_v1.0.3.sh
#
# Requires:
#   - Frozen weights at phase1_model_training/outputs/releases/v1.0.3/weights/
#   - Datasets/real/cityscapes/val_coco.json
#   - Datasets/real/kitti/val_coco.json
#   (run prepare_real_val_coco.py first if these don't exist)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RELEASE_TAG="v1.0.3"
WEIGHTS_DIR="${REPO_ROOT}/phase1_model_training/outputs/releases/${RELEASE_TAG}/weights"
LOG_DIR="${REPO_ROOT}/phase1_model_training/logs/real_baseline_${RELEASE_TAG}"
EVAL_SCRIPT="${REPO_ROOT}/phase1_model_training/train/btl_stage1_real_val.py"

mkdir -p "${LOG_DIR}"

# ── Preflight ─────────────────────────────────────────────────────────────────
echo "=== BTL++ Real Baseline Preflight (${RELEASE_TAG}) ==="

for ds in cityscapes kitti; do
    json="${REPO_ROOT}/Datasets/real/${ds}/val_coco.json"
    if [[ ! -f "${json}" ]]; then
        echo "ERROR: ${json} not found."
        echo "       Run: python phase1_model_training/scripts/prepare_real_val_coco.py --workspace ${REPO_ROOT}"
        exit 1
    fi
    echo "  [OK] ${ds} val_coco.json"
done

for arch in yolov8 yolov10; do
    for level in L1 L2 L3; do
        wf="${WEIGHTS_DIR}/${arch}_${level}_foundation.pt"
        if [[ ! -f "${wf}" ]]; then
            echo "ERROR: weights not found: ${wf}"
            exit 1
        fi
        echo "  [OK] ${arch}_${level}_foundation.pt"
    done
done
echo "Preflight passed."
echo ""

# ── Submit ────────────────────────────────────────────────────────────────────
declare -A JOB_IDS
for arch in yolov8 yolov10; do
    for level in L1 L2 L3; do
        WPATH="${WEIGHTS_DIR}/${arch}_${level}_foundation.pt"
        JOB_NAME="realbase_${arch}_${level}_${RELEASE_TAG}"
        LOG_OUT="${LOG_DIR}/${arch}_${level}_%j.log"

        PYTHON="/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python"
        if [[ ! -x "${PYTHON}" ]]; then
            PYTHON="python"
        fi

        JID=$(sbatch --parsable \
            --job-name="${JOB_NAME}" \
            --partition=GPU \
            --gres=gpu:A5500:1 \
            --cpus-per-task=8 \
            --mem=32G \
            --time=01:00:00 \
            --output="${LOG_OUT}" \
            --wrap="
set -euo pipefail
cd ${REPO_ROOT}
PYTHON=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python
[[ ! -x \"\${PYTHON}\" ]] && PYTHON=python
export PYTHONUNBUFFERED=1
echo '=== Real Baseline: ${arch}_${level} ==='
\${PYTHON} ${EVAL_SCRIPT} \
    --arch ${arch} \
    --weights ${WPATH} \
    --source-level ${level} \
    --datasets cityscapes kitti \
    --workspace ${REPO_ROOT} \
    --batch-size 8 \
    --num-workers 4
echo '=== DONE: ${arch}_${level} ==='
")
        JOB_IDS["${arch}_${level}"]="${JID}"
        echo "Submitted ${arch}_${level}  -> job ${JID}"
    done
done

echo ""
echo "=== Submission complete ==="
echo "Monitor with:  squeue -u \$USER -o '%.10i %.20j %.8T %.12M'"
echo ""
echo "Job ID map:"
for key in "${!JOB_IDS[@]}"; do
    echo "  ${key}  -> ${JOB_IDS[$key]}"
done

# Write manifest
MANIFEST="${REPO_ROOT}/phase1_model_training/outputs/releases/${RELEASE_TAG}/real_baseline_submit_manifest.json"
python3 -c "
import json, datetime
manifest = {
    'submitted_utc': datetime.datetime.utcnow().isoformat(),
    'release_tag': '${RELEASE_TAG}',
    'mlflow_experiment': 'Stage1_Real_Baseline',
    'datasets': ['cityscapes', 'kitti'],
    'jobs': $(python3 -c "import json; d=$(python3 -c "
keys=['yolov8_L1','yolov8_L2','yolov8_L3','yolov10_L1','yolov10_L2','yolov10_L3']
ids=[$(for k in "${!JOB_IDS[@]}"; do echo -n "'${JOB_IDS[$k]}',"; done)]
print(dict(zip(keys,ids)))
"); print(json.dumps(d))")
}
print(json.dumps(manifest, indent=2))
" > "${MANIFEST}" 2>/dev/null || echo "  (manifest write skipped)"

echo "Check results: ls phase1_model_training/outputs/eval_reports/*_real_*_summary.json"
