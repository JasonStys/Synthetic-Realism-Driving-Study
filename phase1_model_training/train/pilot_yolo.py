#!/usr/bin/env python3
"""
Pilot: synthetic pre-training with Ultralytics YOLO (BTL-friendly defaults).

Prereqs:
  pip install ultralytics

Usage (repo root):
  python phase1_model_training/scripts/export_urbansyn_yolo.py
  python phase1_model_training/train/pilot_yolo.py --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml

Optional Mixup (protocol): pass --mixup 0.15 (Ultralytics supports mixup arg on train).

After synthetic training: **`train/fc_reinit_yolo.py`** → **`train/finetune_real_yolo.py`**
(see **`docs/BTL_TRAINING_RUNBOOK.md`**).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_TRAIN = Path(__file__).resolve().parent
if str(_TRAIN) not in sys.path:
    sys.path.insert(0, str(_TRAIN))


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
    ap.add_argument(
        "--btl-auto-fc-reinit",
        action="store_true",
        help="BTL++: after Stage-1 synthetic training, re-init Detect cv3 (cls head) and save bridge checkpoint + manifest",
    )
    ap.add_argument(
        "--btl-bridge-out",
        type=Path,
        default=None,
        help="Output path for bridged weights (default: <project>/<name>/weights/best_btl_bridge.pt)",
    )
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
    run_dir = args.project.resolve() / args.name
    print("Done. Weights under:", run_dir)

    if args.btl_auto_fc_reinit:
        from datetime import datetime, timezone

        import json
        import torch
        from fc_reinit_yolo import reinit_detect_cv3

        best_pt = run_dir / "weights" / "best.pt"
        if not best_pt.is_file():
            best_pt = run_dir / "weights" / "last.pt"
        if not best_pt.is_file():
            print("ERROR: no best.pt or last.pt for --btl-auto-fc-reinit", file=sys.stderr)
            return 1

        bridge_out = args.btl_bridge_out.resolve() if args.btl_bridge_out else (run_dir / "weights" / "best_btl_bridge.pt")
        bridge_out.parent.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(args.seed)
        yolo = YOLO(str(best_pt))
        n_ops, head_name = reinit_detect_cv3(yolo.model)
        yolo.save(str(bridge_out))

        man = bridge_out.with_suffix(bridge_out.suffix + ".btl_fc_reinit.json")
        man.write_text(
            json.dumps(
                {
                    "btl_fc_reinit": True,
                    "detect_head": head_name,
                    "source_weights": str(best_pt.resolve()),
                    "output_weights": str(bridge_out.resolve()),
                    "cv3_ops_reinitialized": n_ops,
                    "stage": "post_synthetic_pretrain",
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"BTL++ bridge: re-init {head_name} cv3 (~{n_ops} ops) → {bridge_out}")
        print(f"Manifest: {man}")
        print("Next: finetune_real_yolo.py --btl-require-fc-reinit --weights", bridge_out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
