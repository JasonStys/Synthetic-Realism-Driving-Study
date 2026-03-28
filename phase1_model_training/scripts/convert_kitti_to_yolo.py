#!/usr/bin/env python3
"""
KITTI object detection (training split) → YOLO 3-class labels for BTL real fine-tuning.

Expects standard layout:
  <kitti-training>/image_2/*.png
  <kitti-training>/label_2/*.txt

Maps KITTI types → unified ids: Car(0), Pedestrian(1), Truck(2).
- Van → Car
- Cyclist, Person_sitting → Pedestrian
- Tram → Truck
- DontCare, Misc → skipped

Usage:
  python phase1_model_training/scripts/convert_kitti_to_yolo.py \\
      --kitti-training Datasets/real/kitti/training \\
      --out Datasets/cache/btl/kitti_yolo
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

_PM = Path(__file__).resolve().parents[1]
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

import cv2  # noqa: E402

from src.yolo_export import bbox_xyxy_to_yolo_line, write_dataset_yaml  # noqa: E402

# KITTI type string → YOLO class id (3-class BTL)
KITTI_TO_YOLO: dict[str, int] = {
    "Car": 0,
    "Van": 0,
    "Truck": 2,
    "Pedestrian": 1,
    "Person_sitting": 1,
    "Cyclist": 1,
    "Tram": 2,
}


def parse_kitti_det_line(line: str) -> tuple[str, float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) < 6:
        return None
    cls = parts[0]
    try:
        x1, y1, x2, y2 = map(float, parts[4:8])
    except (ValueError, IndexError):
        return None
    return cls, x1, y1, x2, y2


def main() -> int:
    ap = argparse.ArgumentParser(description="KITTI training → YOLO 3-class dataset")
    ap.add_argument("--kitti-training", type=Path, required=True, help="Path to .../training (image_2 + label_2)")
    ap.add_argument("--out", type=Path, required=True, help="Output YOLO root")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-images", type=int, default=0, help="0 = use all paired images")
    args = ap.parse_args()

    tr = args.kitti_training.resolve()
    img_dir = tr / "image_2"
    lbl_dir = tr / "label_2"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        print(f"ERROR: need {img_dir} and {lbl_dir}", file=sys.stderr)
        return 1

    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(img_dir.glob("*.png")):
        lab = lbl_dir / f"{img_path.stem}.txt"
        if lab.is_file():
            pairs.append((img_path, lab))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    if args.max_images and args.max_images > 0:
        pairs = pairs[: min(args.max_images, len(pairs))]

    n = len(pairs)
    if n == 0:
        print("ERROR: no image_2/label_2 pairs", file=sys.stderr)
        return 1

    n_val = max(1, int(round(n * args.val_fraction))) if n > 1 else 0
    if n_val >= n:
        n_val = max(1, n - 1) if n > 1 else 0
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    out = args.out.resolve()
    for split, plist in (("train", train_pairs), ("val", val_pairs)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"written": 0, "skipped": 0, "boxes": 0}

    def process(img_path: Path, lab_path: Path, split: str) -> None:
        im = cv2.imread(str(img_path))
        if im is None:
            stats["skipped"] += 1
            return
        h, w = im.shape[:2]
        lines: list[str] = []
        for line in lab_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = parse_kitti_det_line(line)
            if p is None:
                continue
            cls, x1, y1, x2, y2 = p
            cid = KITTI_TO_YOLO.get(cls)
            if cid is None:
                continue
            s = bbox_xyxy_to_yolo_line(x1, y1, x2, y2, w, h, cid)
            if s:
                lines.append(s)
                stats["boxes"] += 1
        if not lines:
            stats["skipped"] += 1
            return
        dst = out / "images" / split / img_path.name
        shutil.copy2(img_path, dst)
        (out / "labels" / split / f"{img_path.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        stats["written"] += 1

    for a, b in train_pairs:
        process(a, b, "train")
    for a, b in val_pairs:
        process(a, b, "val")

    write_dataset_yaml(out)
    print("KITTI training dir:", tr)
    print("Images written:", stats["written"], "| boxes:", stats["boxes"], "| skipped:", stats["skipped"])
    print("train:", len(train_pairs), "val:", len(val_pairs))
    print("Wrote:", out / "dataset.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
