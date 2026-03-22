#!/usr/bin/env python3
"""
Quick checks before starting YOLO training: imports, CUDA, dataset.yaml, image/label counts.

Usage:
  python phase1_model_training/scripts/preflight_training.py \\
      --data Datasets/cache/btl/urbansyn_yolo/dataset.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="dataset.yaml to validate")
    args = ap.parse_args()

    ok = True

    try:
        import torch

        print("torch:", torch.__version__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("cuda device:", torch.cuda.get_device_name(0))
    except ImportError as e:
        print("WARN: torch not installed:", e)
        ok = False

    try:
        import ultralytics

        print("ultralytics:", ultralytics.__version__)
    except ImportError:
        print("WARN: ultralytics not installed — pip install ultralytics")
        ok = False

    if args.data:
        p = args.data.resolve()
        if not p.is_file():
            print(f"ERROR: dataset.yaml missing: {p}")
            return 1
        try:
            import yaml

            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"ERROR: cannot read yaml: {e}")
            return 1
        root = Path(cfg.get("path", p.parent))
        train_rel = Path(cfg.get("train", "images/train"))
        val_rel = Path(cfg.get("val", "images/val"))
        train_dir = root / train_rel
        val_dir = root / val_rel
        lab_train = root / Path(str(train_rel).replace("images", "labels"))
        lab_val = root / Path(str(val_rel).replace("images", "labels"))
        print("dataset path:", root)
        print("train dir:", train_dir, "| exists:", train_dir.is_dir())
        print("val dir:  ", val_dir, "| exists:", val_dir.is_dir())
        if train_dir.is_dir():
            exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            n_img = sum(len(list(train_dir.glob(e))) for e in exts)
            n_lab = len(list(lab_train.glob("*.txt"))) if lab_train.is_dir() else 0
            print(f"  train images: {n_img} | labels: {n_lab}")
        if val_dir.is_dir():
            exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            n_img = sum(len(list(val_dir.glob(e))) for e in exts)
            n_lab = len(list(lab_val.glob("*.txt"))) if lab_val.is_dir() else 0
            print(f"  val images: {n_img} | labels: {n_lab}")
        if not ok:
            print("\nInstall missing deps, then re-run.")
    elif not ok:
        print("\nPreflight: install training deps (requirements-train.txt).")

    print("\nPreflight:", "OK" if ok else "WARN (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
