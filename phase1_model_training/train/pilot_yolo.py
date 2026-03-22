#!/usr/bin/env python3
"""
Pilot: synthetic pre-training with Ultralytics YOLO (BTL-friendly defaults).

Prereqs:
  pip install ultralytics

Usage (repo root):
  python phase1_model_training/scripts/export_urbansyn_yolo.py
  python phase1_model_training/train/pilot_yolo.py --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml

Optional Mixup (protocol): pass --mixup 0.15 (Ultralytics supports mixup arg on train).

FC reinit before real fine-tune is NOT automatic here — export a checkpoint then run a second
script or manually re-init the detection head in your framework; see phase1 docs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="BTL pilot YOLO train (Ultralytics)")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path("Datasets/cache/btl/urbansyn_yolo/dataset.yaml"),
        help="dataset.yaml from export_urbansyn_yolo.py",
    )
    ap.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics model name or .pt")
    ap.add_argument("--epochs", type=int, default=100, help="Synthetic pretrain epochs (protocol: 100)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", type=str, default="", help="e.g. 0 or cpu")
    ap.add_argument("--project", type=Path, default=Path("phase1_model_training/outputs/runs"))
    ap.add_argument("--name", type=str, default="btl_urbansyn_pilot")
    ap.add_argument("--mixup", type=float, default=0.0, help="e.g. 0.15 for Mixup regularization")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = args.data.resolve()
    if not data.is_file():
        print(
            f"ERROR: dataset yaml not found: {data}\n"
            "Run: python phase1_model_training/scripts/export_urbansyn_yolo.py",
            file=sys.stderr,
        )
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics", file=sys.stderr)
        return 1

    args.project.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    train_kw: dict = dict(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project.resolve()),
        name=args.name,
        seed=args.seed,
        exist_ok=True,
    )
    if args.device:
        train_kw["device"] = args.device
    if args.mixup > 0:
        train_kw["mixup"] = args.mixup

    print("Training with:", train_kw)
    model.train(**train_kw)
    print("Done. Weights under:", args.project / args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
