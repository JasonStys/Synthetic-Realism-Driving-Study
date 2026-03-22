#!/usr/bin/env python3
"""
Bridged Transfer: re-initialize YOLO **classification** conv stacks (cv3) on the Detect head
before real-data fine-tuning — strips synthetic-specific classifier logits.

Tested against Ultralytics YOLOv8-style `Detect` modules (`cv2` = box, `cv3` = cls).

Usage:
  python phase1_model_training/train/fc_reinit_yolo.py \\
      --weights phase1_model_training/outputs/runs/btl_urbansyn_pilot/weights/best.pt \\
      --out phase1_model_training/outputs/runs/btl_urbansyn_pilot/weights/best_reinit.pt

Then fine-tune on real data:
  python phase1_model_training/train/finetune_real_yolo.py --weights .../best_reinit.pt --data ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def _reinit_sequential_modules(seq: torch.nn.Module) -> int:
    n = 0
    for layer in seq.modules():
        if isinstance(layer, torch.nn.Conv2d):
            torch.nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
            n += 1
        elif isinstance(layer, torch.nn.BatchNorm2d):
            torch.nn.init.ones_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
            n += 1
    return n


def find_detect_module(yolo_model: torch.nn.Module) -> torch.nn.Module:
    """
    Ultralytics: `yolo.model` is DetectionTask; last layer of `.model` is usually Detect.
    """
    for m in yolo_model.modules():
        if m.__class__.__name__ == "Detect" and hasattr(m, "cv3"):
            return m
    inner = getattr(yolo_model, "model", None)
    if inner is not None and hasattr(inner, "model"):
        seq = inner.model
        if seq is not None and len(seq) > 0:
            last = seq[-1]
            if last.__class__.__name__ == "Detect" and hasattr(last, "cv3"):
                return last
    raise RuntimeError("Could not find Detect head with cv3 — check Ultralytics YOLOv8-style weights.")


def reinit_detect_cv3(yolo_model: torch.nn.Module) -> tuple[int, str]:
    """Re-init all `cv3` (classification) branches. Returns (rough op count, head name)."""
    detect = find_detect_module(yolo_model)
    touched = 0
    for seq in detect.cv3:
        touched += _reinit_sequential_modules(seq)
    return touched, detect.__class__.__name__


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-init YOLO Detect cls head (cv3) for BTL bridge")
    ap.add_argument("--weights", type=Path, required=True, help="Synthetic-trained best.pt")
    ap.add_argument("--out", type=Path, required=True, help="Output checkpoint path (.pt)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics torch", file=sys.stderr)
        return 1

    w = args.weights.resolve()
    if not w.is_file():
        print(f"ERROR: weights not found: {w}", file=sys.stderr)
        return 1

    torch.manual_seed(args.seed)
    yolo = YOLO(str(w))
    n, head_name = reinit_detect_cv3(yolo.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(args.out.resolve()))

    print(f"Detect head: {head_name} | re-inited cv3 submodules (Conv/BN ops counted): ~{n}")
    print(f"Saved: {args.out.resolve()}")
    print("Next: finetune_real_yolo.py --weights", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
