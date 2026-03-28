#!/usr/bin/env python3
"""
Bridged Transfer++: re-initialize **classification** and **box regression** layers on a
torchvision Faster R-CNN ROI head after synthetic pre-training — removes synthetic-specific
classifier logits before real-data adaptation.

Targets ``model.roi_heads.box_predictor`` (``FastRCNNPredictor``: ``cls_score``, ``bbox_pred``).

Usage:
  python phase1_model_training/train/fc_reinit_frcnn.py \\
      --weights faster_rcnn_synth.pth \\
      --out faster_rcnn_bridge.pth

Then load ``faster_rcnn_bridge.pth`` for KITTI/Cityscapes fine-tuning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn


def _init_linear(m: nn.Linear) -> None:
    nn.init.normal_(m.weight, std=0.01)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


def reinit_fast_rcnn_predictor(box_predictor: nn.Module) -> tuple[int, str]:
    """
    Re-init ``cls_score`` and ``bbox_pred`` Linear layers (torchvision FastRCNNPredictor).
    Returns (layer_count, class name).
    """
    n = 0
    for name in ("cls_score", "bbox_pred"):
        mod = getattr(box_predictor, name, None)
        if mod is None:
            continue
        if isinstance(mod, nn.Linear):
            _init_linear(mod)
            n += 1
        else:
            for sub in mod.modules():
                if isinstance(sub, nn.Linear):
                    _init_linear(sub)
                    n += 1
    return n, box_predictor.__class__.__name__


def reinit_faster_rcnn_roi_heads(model: nn.Module) -> tuple[int, str]:
    """Find ROI box_predictor on a torchvision detection model and re-init cls/box heads."""
    rh = getattr(model, "roi_heads", None)
    if rh is None:
        raise RuntimeError("Model has no roi_heads — expected torchvision Faster R-CNN / Mask R-CNN.")
    bp = getattr(rh, "box_predictor", None)
    if bp is None:
        raise RuntimeError("roi_heads has no box_predictor.")
    return reinit_fast_rcnn_predictor(bp)


def main() -> int:
    ap = argparse.ArgumentParser(description="BTL++: re-init Faster R-CNN ROI cls/box heads")
    ap.add_argument("--weights", type=Path, required=True, help="Synthetic-trained .pth (pickled nn.Module)")
    ap.add_argument("--out", type=Path, required=True, help="Output checkpoint path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    w = args.weights.resolve()
    if not w.is_file():
        print(f"ERROR: weights not found: {w}", file=sys.stderr)
        return 1

    torch.manual_seed(args.seed)

    try:
        ckpt = torch.load(str(w), map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(str(w), map_location="cpu")

    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
    elif isinstance(ckpt, nn.Module):
        model = ckpt
    else:
        print(
            "ERROR: expected a pickled torchvision Faster R-CNN module or dict with 'model' key.\n"
            "If you only have state_dict, build the model, load_state_dict, then call\n"
            "  reinit_faster_rcnn_roi_heads(model)\n"
            "in Python before real fine-tuning.",
            file=sys.stderr,
        )
        return 1

    n, head_name = reinit_faster_rcnn_roi_heads(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, str(args.out.resolve()))
    print(f"ROI head: {head_name} | re-inited cls/box layers (ops counted): ~{n}")
    print(f"Saved: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
