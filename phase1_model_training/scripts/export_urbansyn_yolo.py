#!/usr/bin/env python3
"""
Build a YOLO-format dataset from UrbanSyn rgb/ + bbox2d/ (3-class BTL).

Writes:
  <out>/images/train|val/*.png
  <out>/labels/train|val/*.txt   (YOLO: class cx cy w h normalized)
  <out>/dataset.yaml             (Ultralytics-compatible)

Usage (repo root):
  pip install -r requirements-phase1.txt opencv-python ultralytics  # ultralytics for train only
  python phase1_model_training/scripts/export_urbansyn_yolo.py \\
      --urbansyn-root Datasets/synthetic/UrbanSyn \\
      --out Datasets/cache/btl/urbansyn_yolo

Requires OpenCV for reading image dimensions (same as phase0).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

# phase1_model_training on path
_PM = Path(__file__).resolve().parents[1]
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

import cv2  # noqa: E402

from src.class_mapping import map_label  # noqa: E402


def load_bbox_json(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("instances", data.get("annotations", []))


def bbox_to_yolo_line(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    img_w: int,
    img_h: int,
    class_id: int,
) -> str | None:
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    if w <= 1 or h <= 1:
        return None
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    cx_n = cx / max(img_w, 1)
    cy_n = cy / max(img_h, 1)
    w_n = w / max(img_w, 1)
    h_n = h / max(img_h, 1)
    if not (0 <= cx_n <= 1 and 0 <= cy_n <= 1 and w_n > 0 and h_n > 0):
        return None
    return f"{class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Export UrbanSyn → YOLO dir for BTL pilot.")
    ap.add_argument(
        "--urbansyn-root",
        type=Path,
        default=Path("Datasets/synthetic/UrbanSyn"),
        help="UrbanSyn root with rgb/ and bbox2d/",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("Datasets/cache/btl/urbansyn_yolo"),
        help="Output YOLO dataset root",
    )
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink images instead of copy (Windows may need admin; default is copy)",
    )
    ap.add_argument("--max-images", type=int, default=0, help="0 = all paired images")
    args = ap.parse_args()

    root = args.urbansyn_root.resolve()
    rgb_dir = root / "rgb"
    bbox_dir = root / "bbox2d"
    if not rgb_dir.is_dir() or not bbox_dir.is_dir():
        print(f"ERROR: Need {rgb_dir} and {bbox_dir}. Run phase0_data_prep/preprocessing/download_urbansyn.py", file=sys.stderr)
        return 1

    pairs: list[tuple[Path, Path]] = []
    for jf in sorted(bbox_dir.glob("bbox2d_*.json")):
        idx = jf.stem.replace("bbox2d_", "", 1)
        im = rgb_dir / f"rgb_{idx}.png"
        if im.is_file():
            pairs.append((im, jf))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    if args.max_images and args.max_images > 0:
        pairs = pairs[: min(args.max_images, len(pairs))]

    n = len(pairs)
    n_val = max(1, int(round(n * args.val_fraction))) if n > 1 else (1 if n == 1 else 0)
    if n_val >= n:
        n_val = max(1, n - 1) if n > 1 else 0
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    out = args.out.resolve()
    for split, plist in (("train", train_pairs), ("val", val_pairs)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "skipped_empty": 0, "skipped_unmapped": 0, "boxes": 0}

    def process_pair(im_path: Path, jf: Path, split: str) -> None:
        objs = load_bbox_json(jf)
        img = cv2.imread(str(im_path))
        if img is None:
            stats["skipped_empty"] += 1
            return
        h, w = img.shape[:2]
        lines: list[str] = []
        for o in objs:
            raw = str(o.get("label", ""))
            m = map_label("urbansyn", raw, drop_misc=True)
            if m is None:
                stats["skipped_unmapped"] += 1
                continue
            bb = o.get("bbox", {})
            try:
                x_min = float(bb.get("xMin", 0))
                y_min = float(bb.get("yMin", 0))
                x_max = float(bb.get("xMax", 0))
                y_max = float(bb.get("yMax", 0))
            except (TypeError, ValueError):
                continue
            line = bbox_to_yolo_line(x_min, y_min, x_max, y_max, w, h, m.unified_id)
            if line:
                lines.append(line)
                stats["boxes"] += 1

        if not lines:
            stats["skipped_empty"] += 1
            return

        stem = im_path.stem
        dst_img = out / "images" / split / im_path.name
        if args.symlink:
            try:
                if dst_img.exists() or dst_img.is_symlink():
                    dst_img.unlink()
                dst_img.symlink_to(im_path.resolve())
            except OSError:
                shutil.copy2(im_path, dst_img)
        else:
            shutil.copy2(im_path, dst_img)

        lab = out / "labels" / split / f"{stem}.txt"
        lab.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[split] += 1

    for im_path, jf in train_pairs:
        process_pair(im_path, jf, "train")
    for im_path, jf in val_pairs:
        process_pair(im_path, jf, "val")

    yaml_text = f"""# BTL UrbanSyn → YOLO (3-class). Generated by export_urbansyn_yolo.py
path: {out.as_posix()}
train: images/train
val: images/val

names:
  0: Car
  1: Pedestrian
  2: Truck
nc: 3
"""
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    print("UrbanSyn root:", root)
    print("Output:", out)
    print("Pairs total:", len(pairs), "| train:", len(train_pairs), "| val:", len(val_pairs))
    print("Images written — train:", stats["train"], "val:", stats["val"])
    print("Boxes:", stats["boxes"], "| skipped no boxes:", stats["skipped_empty"], "| unmapped labels:", stats["skipped_unmapped"])
    print("Wrote:", out / "dataset.yaml")
    print("\nNext: python phase1_model_training/train/pilot_yolo.py --data", out / "dataset.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
