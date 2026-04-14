#!/usr/bin/env python3
"""
precache_engine_weights.py — Download and cache Faster R-CNN and DINO pretrained
weights to ~/.cache/torch/ BEFORE submitting engine foundation jobs to Slurm.

Run this ONCE on the login node (which has internet access):

    conda activate realism_study
    python phase1_model_training/scripts/precache_engine_weights.py

The compute nodes at BTL HPC have no internet access. Weights are stored in
~/.cache/torch/hub/ (torchvision) and ~/.cache/torch/hub/checkpoints/ (torch.hub),
both of which are shared via NFS across all nodes.

Weights cached:
  - FasterRCNN_ResNet50_FPN_V2 backbone + head  (~170 MB)
  - DINO ViT-S/16 (facebookresearch/dino)        (~80 MB)
"""

from __future__ import annotations

import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Torch / torchvision imports (requires conda env to be active)
# ──────────────────────────────────────────────────────────────────────────────
try:
    import torch
    import torchvision
except ImportError:
    sys.exit("ERROR: torch and torchvision must be importable. Activate realism_study first.")

TORCH_HOME = Path(torch.hub.get_dir())
CACHE_DIR  = TORCH_HOME / "checkpoints"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

print(f"Torch hub cache dir : {TORCH_HOME}")
print(f"Checkpoint cache    : {CACHE_DIR}")
print()


def _cache_size(path: Path) -> str:
    mb = path.stat().st_size / 1024 / 1024
    return f"{mb:.1f} MB"


# ──────────────────────────────────────────────────────────────────────────────
# 1. Faster R-CNN ResNet-50 FPN v2
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("[1/2] Caching FasterRCNN_ResNet50_FPN_V2 weights …")
print("=" * 60)
try:
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights,
    )
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    # Calling .url triggers the download if not already cached
    print(f"  Source URL : {weights.url}")
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    del model
    print("  Faster R-CNN weights: CACHED OK")
except Exception as e:
    print(f"  ERROR caching Faster R-CNN: {e}", file=sys.stderr)
    print("  Manually download from: https://download.pytorch.org/models/", file=sys.stderr)

print()

# ──────────────────────────────────────────────────────────────────────────────
# 2. DINO ViT-S/16 (facebookresearch/dino)
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("[2/2] Caching DINO ViT-S/16 backbone …")
print("=" * 60)
try:
    backbone = torch.hub.load(
        "facebookresearch/dino:main",
        "dino_vits16",
        pretrained=True,
        # force_reload=False keeps the cached copy if already downloaded
    )
    del backbone
    print("  DINO ViT-S/16 weights: CACHED OK")
except Exception as e:
    print(f"  ERROR caching DINO: {e}", file=sys.stderr)
    dino_direct = (
        "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/"
        "dino_deitsmall16_pretrain.pth"
    )
    fallback_path = CACHE_DIR / "dino_deitsmall16_pretrain.pth"
    if not fallback_path.is_file():
        print(f"  Attempting direct download -> {fallback_path} …", file=sys.stderr)
        try:
            urllib.request.urlretrieve(dino_direct, fallback_path)
            print(f"  Direct download OK: {_cache_size(fallback_path)}", file=sys.stderr)
        except Exception as e2:
            print(f"  Direct download also failed: {e2}", file=sys.stderr)
            print("  Manually download from:", dino_direct, file=sys.stderr)
    else:
        print(f"  Fallback file already present: {fallback_path} ({_cache_size(fallback_path)})")

print()

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Cache inventory:")
for p in sorted(CACHE_DIR.glob("*.pth")) + sorted(CACHE_DIR.glob("*.pt")):
    print(f"  {p.name:60s}  {_cache_size(p)}")
print()
print("Done. Submit engine jobs now:")
print("  bash phase1_model_training/scripts/submit_engine_foundation_v1.0.3.sh")
