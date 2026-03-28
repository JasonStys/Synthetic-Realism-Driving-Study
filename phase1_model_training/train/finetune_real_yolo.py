#!/usr/bin/env python3
"""
Fine-tune a (synthetic-pretrained or FC-reinited) YOLO checkpoint on **real** YOLO data.

Use a dataset.yaml produced from KITTI/Cityscapes conversion (see scripts/convert_kitti_to_yolo.py)
or any Ultratics-compatible 3-class YOLO layout.

Typical BTL flow:
  1) pilot_yolo.py (100 ep synthetic)
  2) fc_reinit_yolo.py → best_reinit.pt
  3) finetune_real_yolo.py --weights best_reinit.pt --data .../kitti_yolo/dataset.yaml

For **10% real increments**, train multiple runs with different `data` yaml or subset exports.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="BTL real fine-tune (Ultralytics)")
    ap.add_argument("--weights", type=Path, required=True, help="best.pt or best_reinit.pt")
    ap.add_argument("--data", type=Path, required=True, help="Real data dataset.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr0", type=float, default=0.001, help="Lower LR for fine-tuning")
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--project", type=Path, default=Path("phase1_model_training/outputs/runs"))
    ap.add_argument("--name", type=str, default="btl_real_finetune")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--btl-require-fc-reinit",
        action="store_true",
        help="BTL++: refuse to fine-tune unless a bridge manifest from fc_reinit_yolo exists beside --weights",
    )
    args = ap.parse_args()

    if not args.weights.is_file():
        print(f"ERROR: {args.weights}", file=sys.stderr)
        return 1
    if not args.data.is_file():
        print(f"ERROR: dataset yaml not found: {args.data}", file=sys.stderr)
        return 1

    w = args.weights.resolve()
    if args.btl_require_fc_reinit:
        manifest = w.with_suffix(w.suffix + ".btl_fc_reinit.json")
        if not manifest.is_file():
            print(
                f"ERROR: --btl-require-fc-reinit but no manifest at {manifest}\n"
                "Run fc_reinit_yolo.py on synthetic best.pt or pilot_yolo.py --btl-auto-fc-reinit first.",
                file=sys.stderr,
            )
            return 1
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            print(f"ERROR: invalid bridge manifest JSON: {manifest}: {e}", file=sys.stderr)
            return 1
        if not meta.get("btl_fc_reinit"):
            print(f"ERROR: manifest missing btl_fc_reinit flag: {manifest}", file=sys.stderr)
            return 1
        if Path(meta.get("output_weights", "")).resolve() != w:
            print(
                "WARNING: manifest output_weights does not match --weights; continuing anyway.",
                file=sys.stderr,
            )

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics", file=sys.stderr)
        return 1

    args.project.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(w))

    train_kw: dict = dict(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        project=str(args.project.resolve()),
        name=args.name,
        seed=args.seed,
        exist_ok=True,
    )
    if args.device:
        train_kw["device"] = args.device

    print("Fine-tuning with:", train_kw)
    model.train(**train_kw)
    print("Done:", args.project / args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
