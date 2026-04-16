#!/usr/bin/env bash
# install_phase2_deps.sh
#
# Install Python dependencies for Phase 2 (DSI S* token + L4 generation).
# Must be run on the LOGIN NODE (internet access via pip --user).
#
# Cluster has no PyPI mirror access via HTTPS from the login node either.
# If this script fails with connection errors, use the offline method below.
#
# === OFFLINE INSTALL (preferred for BTL HPC) ===
#
# On an external internet machine:
#   pip download diffusers==0.27.2 transformers==4.40.2 accelerate>=0.29 \
#                 safetensors>=0.4 nltk==3.8.1 sentencepiece \
#       -d /tmp/btl_phase2_wheels/ --platform linux_x86_64 --only-binary=:all:
#   rsync -avP /tmp/btl_phase2_wheels/ USER@cluster:~/btl_phase2_wheels/
#
# Then on the cluster login node:
#   pip install --user --no-index --find-links ~/btl_phase2_wheels/ \
#       diffusers transformers accelerate safetensors nltk sentencepiece
#
# === SDXL / SD v1.5 MODEL WEIGHTS ===
#
# SD v1.5 is pulled via HuggingFace Hub at runtime.  Cache to disk first:
#
# On external machine:
#   python -c "
# from diffusers import StableDiffusionPipeline
# pipe = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5')
# # automatically cached at ~/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5
# "
# Then transfer the HF cache:
#   rsync -avP ~/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5 \
#       USER@cluster:~/.cache/huggingface/hub/
#
set -euo pipefail

echo "=== Phase 2 Python dependency installer ==="
echo "Attempting pip install --user (requires PyPI/internet on login node)"
echo ""

PIP=/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/pip

# Core Phase 2 deps
DEPS=(
    "diffusers==0.27.2"
    "transformers==4.40.2"
    "accelerate>=0.29"
    "safetensors>=0.4"
    "nltk==3.8.1"
    "sentencepiece"
)

set +e
"${PIP}" install --user "${DEPS[@]}" 2>&1
STATUS=$?
set -e

if [[ "${STATUS}" -ne 0 ]]; then
    echo ""
    echo "ERROR: pip install failed. Cluster likely has no internet access."
    echo ""
    echo "Use the offline install method documented at the top of this script."
    echo "Wheel file location (if already present): ~/btl_phase2_wheels/"
    exit "${STATUS}"
fi

echo ""
echo "=== Installing NLTK corpora (wordnet) ==="
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python -c "
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
print('NLTK corpora: OK')
"

echo ""
echo "=== Verifying installs ==="
/cm/shared/apps/anaconda3/2023.09/envs/pytorch/bin/python -c "
import diffusers, transformers, nltk
print('diffusers   :', diffusers.__version__)
print('transformers:', transformers.__version__)
print('nltk        :', nltk.__version__)
"

echo ""
echo "All Phase 2 deps installed."
echo "Next: ensure SD v1.5 weights are cached, then run:"
echo "  bash phase1_model_training/scripts/submit_dsi_stage.sh"
