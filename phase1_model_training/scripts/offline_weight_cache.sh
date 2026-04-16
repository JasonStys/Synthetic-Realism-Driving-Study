#!/usr/bin/env bash
# offline_weight_cache.sh
#
# The BTL HPC cluster has no outbound internet on login or compute nodes.
# Run this script on an EXTERNAL machine that has internet access to download
# the required model weights, then scp/rsync them to the cluster.
#
# Requirements for external machine:
#   pip install torch torchvision
#
# Usage (on external machine with internet):
#   bash offline_weight_cache.sh --download
#
# Usage (scp to cluster after download):
#   bash offline_weight_cache.sh --transfer USER@btl-cluster.example.com
#
# After transfer, verify and submit:
#   bash phase1_model_training/scripts/submit_engine_foundation_v1.0.3.sh
#
set -euo pipefail

MODE="${1:-}"
CLUSTER_HOST="${2:-}"

CACHE_DIR="${HOME}/.cache/torch/hub/checkpoints"
mkdir -p "${CACHE_DIR}"

FRCNN_URL="https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
FRCNN_FILE="fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
DINO_URL="https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
DINO_FILE="dino_deitsmall16_pretrain.pth"

# Also need the DINO hub code (usually cached by torch.hub.load on internet machine)
DINO_HUB_DIR="${HOME}/.cache/torch/hub/facebookresearch_dino_main"

if [[ "${MODE}" == "--download" ]]; then
    echo "=== Downloading Faster R-CNN weights (~170 MB) ==="
    python3 -c "
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
print('  Faster R-CNN: OK')
del m
"
    echo ""
    echo "=== Downloading DINO ViT-S/16 weights (~80 MB) ==="
    python3 -c "
import torch
torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True)
print('  DINO ViT-S/16: OK')
"
    echo ""
    echo "=== Cached files ==="
    ls -lh "${CACHE_DIR}"/*.pth "${CACHE_DIR}"/*.pt 2>/dev/null || true
    echo ""
    echo "Done. Now run with --transfer USER@cluster to copy to HPC."

elif [[ "${MODE}" == "--transfer" ]]; then
    [[ -z "${CLUSTER_HOST}" ]] && { echo "Usage: $0 --transfer USER@host"; exit 1; }
    echo "=== Transferring weight files to ${CLUSTER_HOST} ==="
    # Create remote cache directory
    ssh "${CLUSTER_HOST}" "mkdir -p ~/.cache/torch/hub/checkpoints"
    # Transfer checkpoint files
    rsync -avP \
        "${CACHE_DIR}/${FRCNN_FILE}" \
        "${CACHE_DIR}/${DINO_FILE}" \
        "${CLUSTER_HOST}:~/.cache/torch/hub/checkpoints/"
    # Transfer DINO hub code directory
    ssh "${CLUSTER_HOST}" "mkdir -p ~/.cache/torch/hub"
    rsync -avP "${DINO_HUB_DIR}/" \
        "${CLUSTER_HOST}:~/.cache/torch/hub/facebookresearch_dino_main/"
    echo ""
    echo "Transfer complete. Verify on cluster:"
    echo "  ls ~/.cache/torch/hub/checkpoints/"
    echo "  bash phase1_model_training/scripts/submit_engine_foundation_v1.0.3.sh"

else
    echo "Usage:"
    echo "  On external internet machine:  bash $0 --download"
    echo "  Transfer to cluster:           bash $0 --transfer USER@btl-cluster"
    echo ""
    echo "Files needed in ~/.cache/torch/hub/checkpoints/ on cluster:"
    echo "  ${FRCNN_FILE}  (~170 MB)"
    echo "  ${DINO_FILE}   (~80  MB)"
    echo ""
    echo "Checksums (verify after transfer):"
    echo "  Faster R-CNN SHA256: fasterrcnn_resnet50_fpn_v2_coco-dd69338a (embedded in filename)"
    echo "  DINO ViT-S/16 MD5:   cf4ffb173eae0de35f99e3d38f0ed44e (fbaipublicfiles)"
fi
