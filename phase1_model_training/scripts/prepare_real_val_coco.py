#!/usr/bin/env python3
"""
prepare_real_val_coco.py — Convert Cityscapes val and KITTI train-val split to
COCO-format annotations for the BTL 3-class taxonomy (Car/Pedestrian/Truck).

Outputs
-------
  Datasets/real/cityscapes/val_coco.json
  Datasets/real/cityscapes/images/  (flat symlinks to leftImg8bit/val/**/*.png)

  Datasets/real/kitti/val_coco.json
  Datasets/real/kitti/images/       (flat symlinks to training/image_2/*.png)

BTL taxonomy mapping
---------------------
  Cityscapes → BTL:
    car, cargroup, caravan  → category_id 1  (Car)
    person, persongroup     → category_id 2  (Pedestrian)
    truck                   → category_id 3  (Truck)

  KITTI → BTL:
    Car, Van                → category_id 1  (Car)
    Pedestrian, Person_sitting → category_id 2  (Pedestrian)
    Truck                   → category_id 3  (Truck)

KITTI split
-----------
  The kitti_train.txt file (3 481 entries) defines the official trainval set.
  We use the last 1 000 entries as a fixed held-out validation set (seeded by
  sorted index, consistent with BTL seed=42 convention).  This gives a
  manageable but representative 1 k-image real-world baseline.

Usage
-----
  python phase1_model_training/scripts/prepare_real_val_coco.py --workspace .
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


# ── BTL taxonomy ────────────────────────────────────────────────────────────
CATEGORIES = [
    {"id": 1, "name": "car",        "supercategory": "vehicle"},
    {"id": 2, "name": "pedestrian", "supercategory": "person"},
    {"id": 3, "name": "truck",      "supercategory": "vehicle"},
]

# ── Cityscapes label mapping ─────────────────────────────────────────────────
CS_MAP = {
    "car":          1,
    "cargroup":     1,
    "caravan":      1,
    "person":       2,
    "persongroup":  2,
    "rider":        2,   # close enough to pedestrian for zero-shot eval
    "truck":        3,
}

# ── KITTI label mapping ───────────────────────────────────────────────────────
KITTI_MAP = {
    "Car":              1,
    "Van":              1,
    "Pedestrian":       2,
    "Person_sitting":   2,
    "Truck":            3,
}


# ─────────────────────────────────────────────────────────────────────────────
# Cityscapes
# ─────────────────────────────────────────────────────────────────────────────

def _cs_polygon_to_bbox(points: list[list[float]]) -> list[float] | None:
    """Convert polygon list [[x,y],...] to [x, y, w, h] COCO bbox."""
    if not points:
        return None
    pts = np.array(points, dtype=np.float32)
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
    w = float(x_max - x_min)
    h = float(y_max - y_min)
    if w < 2 or h < 2:
        return None
    return [float(x_min), float(y_min), w, h]


def prepare_cityscapes(
    gt_dir:   Path,
    img_dir:  Path,
    out_dir:  Path,
) -> None:
    """
    Convert Cityscapes val gtFine polygon JSONs to a flat COCO val_coco.json.
    Creates symlinks in out_dir/images/ pointing to the real PNGs.
    """
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    coco: dict = {"info": {"description": "Cityscapes val – BTL 3-class"},
                  "categories": CATEGORIES, "images": [], "annotations": []}
    img_id  = 0
    ann_id  = 0

    json_files = sorted(gt_dir.rglob("*_polygons.json"))
    print(f"  Cityscapes: found {len(json_files)} polygon JSON files in {gt_dir}")

    for jf in json_files:
        data = json.loads(jf.read_text())

        # Derive image filename: replace gtFine with leftImg8bit in path
        city = jf.parent.name
        stem = jf.stem.replace("_gtFine_polygons", "")
        png_name = f"{stem}_leftImg8bit.png"
        src_png  = img_dir / city / png_name

        if not src_png.is_file():
            print(f"    [warn] image not found: {src_png} — skipping")
            continue

        # Flat symlink: images/<city>_<stem>.png  (avoids name collisions)
        flat_name = f"{city}_{png_name}"
        link_dst  = images_out / flat_name
        if not link_dst.exists():
            link_dst.symlink_to(src_png.resolve())

        img_h = data["imgHeight"]
        img_w = data["imgWidth"]
        img_id += 1

        coco["images"].append({
            "id":        img_id,
            "file_name": flat_name,
            "height":    img_h,
            "width":     img_w,
        })

        for obj in data.get("objects", []):
            cat_id = CS_MAP.get(obj["label"])
            if cat_id is None:
                continue
            pts   = obj.get("polygon") or []
            bbox  = _cs_polygon_to_bbox(pts)
            if bbox is None:
                continue
            ann_id += 1
            coco["annotations"].append({
                "id":          ann_id,
                "image_id":    img_id,
                "category_id": cat_id,
                "bbox":        bbox,
                "area":        bbox[2] * bbox[3],
                "iscrowd":     0,
            })

    out_json = out_dir / "val_coco.json"
    out_json.write_text(json.dumps(coco, indent=2))
    n_imgs = len(coco["images"])
    n_anns = len(coco["annotations"])
    by_cat = {c["name"]: 0 for c in CATEGORIES}
    for a in coco["annotations"]:
        by_cat[next(c["name"] for c in CATEGORIES if c["id"] == a["category_id"])] += 1
    print(f"  Cityscapes val_coco.json written: {n_imgs} images, {n_anns} annotations")
    print(f"    per-class: {by_cat}")
    print(f"    -> {out_json}")


# ─────────────────────────────────────────────────────────────────────────────
# KITTI
# ─────────────────────────────────────────────────────────────────────────────

def _kitti_label_to_bbox(parts: list[str]) -> list[float] | None:
    """
    KITTI label format: cls trunc occ alpha x1 y1 x2 y2 ...
    Returns [x, y, w, h] COCO bbox from pixel coords.
    """
    try:
        x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
        w = x2 - x1
        h = y2 - y1
        if w < 2 or h < 2:
            return None
        return [x1, y1, w, h]
    except (ValueError, IndexError):
        return None


def prepare_kitti(
    label_dir:   Path,
    image_dir:   Path,
    train_list:  Path,
    out_dir:     Path,
    val_size:    int = 1000,
) -> None:
    """
    Use the last val_size entries from kitti_train.txt as a fixed val split.
    Paths in kitti_train.txt are Windows-style; we normalise them.
    """
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    # Parse split list (Windows paths → local filenames)
    raw_lines = [l.strip() for l in train_list.read_text().splitlines() if l.strip()]
    # Extract numeric IDs robustly
    ids = []
    for line in raw_lines:
        # e.g. "training\image_2\000003.png" or just "000003"
        stem = Path(line.replace("\\", "/")).stem  # "000003"
        ids.append(stem)

    ids_sorted = sorted(set(ids))                      # deterministic order
    val_ids    = ids_sorted[-val_size:]                # last val_size as val
    print(f"  KITTI: {len(ids_sorted)} unique IDs; using last {val_size} as val split")

    coco: dict = {"info": {"description": "KITTI trainval-last1k – BTL 3-class"},
                  "categories": CATEGORIES, "images": [], "annotations": []}
    img_id  = 0
    ann_id  = 0
    skipped = 0

    for stem in val_ids:
        png_path = image_dir / f"{stem}.png"
        lbl_path = label_dir / f"{stem}.txt"

        if not png_path.is_file():
            skipped += 1
            continue

        # Flat symlink
        flat_name = f"{stem}.png"
        link_dst  = images_out / flat_name
        if not link_dst.exists():
            link_dst.symlink_to(png_path.resolve())

        img_id += 1
        # KITTI images are 1242×375 standard; read exact size from PIL if available
        try:
            from PIL import Image as _PIL
            with _PIL.open(png_path) as im:
                img_w, img_h = im.size
        except Exception:
            img_w, img_h = 1242, 375

        coco["images"].append({
            "id":        img_id,
            "file_name": flat_name,
            "height":    img_h,
            "width":     img_w,
        })

        if lbl_path.is_file():
            for line in lbl_path.read_text().strip().splitlines():
                parts  = line.split()
                if not parts:
                    continue
                cat_id = KITTI_MAP.get(parts[0])
                if cat_id is None:
                    continue
                bbox = _kitti_label_to_bbox(parts)
                if bbox is None:
                    continue
                ann_id += 1
                coco["annotations"].append({
                    "id":          ann_id,
                    "image_id":    img_id,
                    "category_id": cat_id,
                    "bbox":        bbox,
                    "area":        bbox[2] * bbox[3],
                    "iscrowd":     0,
                })

    out_json = out_dir / "val_coco.json"
    out_json.write_text(json.dumps(coco, indent=2))
    n_imgs = len(coco["images"])
    n_anns = len(coco["annotations"])
    by_cat = {c["name"]: 0 for c in CATEGORIES}
    for a in coco["annotations"]:
        by_cat[next(c["name"] for c in CATEGORIES if c["id"] == a["category_id"])] += 1
    print(f"  KITTI val_coco.json written: {n_imgs} images, {n_anns} annotations (skipped={skipped})")
    print(f"    per-class: {by_cat}")
    print(f"    -> {out_json}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def prepare_cityscapes_train(
    gt_dir:   Path,
    img_dir:  Path,
    out_dir:  Path,
) -> None:
    """Convert Cityscapes training split to COCO train_coco.json."""
    images_out = out_dir / "images_train"
    images_out.mkdir(parents=True, exist_ok=True)

    coco: dict = {"info": {"description": "Cityscapes train – BTL 3-class"},
                  "categories": CATEGORIES, "images": [], "annotations": []}
    img_id = 0
    ann_id = 0

    json_files = sorted(gt_dir.rglob("*_polygons.json"))
    print(f"  Cityscapes train: found {len(json_files)} polygon JSON files in {gt_dir}")

    for jf in json_files:
        data = json.loads(jf.read_text())
        city = jf.parent.name
        stem = jf.stem.replace("_gtFine_polygons", "")
        png_name = f"{stem}_leftImg8bit.png"
        src_png = img_dir / city / png_name
        if not src_png.is_file():
            continue

        flat_name = f"{city}_{png_name}"
        link_dst = images_out / flat_name
        if not link_dst.exists():
            link_dst.symlink_to(src_png.resolve())

        img_id += 1
        coco["images"].append({
            "id": img_id, "file_name": flat_name,
            "height": data["imgHeight"], "width": data["imgWidth"],
        })

        for obj in data.get("objects", []):
            cat_id = CS_MAP.get(obj["label"])
            if cat_id is None:
                continue
            bbox = _cs_polygon_to_bbox(obj.get("polygon") or [])
            if bbox is None:
                continue
            ann_id += 1
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cat_id,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })

    out_json = out_dir / "train_coco.json"
    out_json.write_text(json.dumps(coco, indent=2))
    by_cat = {c["name"]: sum(1 for a in coco["annotations"] if a["category_id"] == c["id"])
              for c in CATEGORIES}
    print(f"  Cityscapes train_coco.json: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} annotations  {by_cat}")
    print(f"    images symlinked -> {images_out}")
    print(f"    -> {out_json}")


def prepare_kitti_train(
    label_dir:   Path,
    image_dir:   Path,
    train_list:  Path,
    out_dir:     Path,
    val_size:    int = 1000,
) -> None:
    """Use the first (N - val_size) entries from kitti_train.txt as the training split."""
    images_out = out_dir / "images_train"
    images_out.mkdir(parents=True, exist_ok=True)

    raw_lines = [l.strip() for l in train_list.read_text().splitlines() if l.strip()]
    ids = sorted(set(Path(l.replace("\\", "/")).stem for l in raw_lines))
    train_ids = ids[:-val_size]  # everything except last val_size
    print(f"  KITTI train: {len(train_ids)} IDs (excluding last {val_size} as val)")

    coco: dict = {"info": {"description": "KITTI trainval-first2481 – BTL 3-class"},
                  "categories": CATEGORIES, "images": [], "annotations": []}
    img_id = 0
    ann_id = 0
    skipped = 0

    for stem in train_ids:
        png_path = image_dir / f"{stem}.png"
        lbl_path = label_dir / f"{stem}.txt"
        if not png_path.is_file():
            skipped += 1
            continue

        flat_name = f"{stem}.png"
        link_dst = images_out / flat_name
        if not link_dst.exists():
            link_dst.symlink_to(png_path.resolve())

        img_id += 1
        try:
            from PIL import Image as _PIL
            with _PIL.open(png_path) as im:
                img_w, img_h = im.size
        except Exception:
            img_w, img_h = 1242, 375

        coco["images"].append({
            "id": img_id, "file_name": flat_name,
            "height": img_h, "width": img_w,
        })

        if lbl_path.is_file():
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if not parts:
                    continue
                cat_id = KITTI_MAP.get(parts[0])
                if cat_id is None:
                    continue
                bbox = _kitti_label_to_bbox(parts)
                if bbox is None:
                    continue
                ann_id += 1
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id,
                    "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
                })

    out_json = out_dir / "train_coco.json"
    out_json.write_text(json.dumps(coco, indent=2))
    by_cat = {c["name"]: sum(1 for a in coco["annotations"] if a["category_id"] == c["id"])
              for c in CATEGORIES}
    print(f"  KITTI train_coco.json: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} annotations (skipped={skipped})  {by_cat}")
    print(f"    -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare real-world COCO JSONs for BTL baseline + Stage 2")
    ap.add_argument("--workspace", default=".", help="Repo root")
    ap.add_argument("--datasets",  nargs="+", default=["cityscapes", "kitti"],
                    choices=["cityscapes", "kitti"])
    ap.add_argument("--split", choices=["val", "train", "both"], default="both",
                    help="Which split(s) to generate (default: both)")
    ap.add_argument("--kitti-val-size", type=int, default=1000,
                    help="Number of KITTI images reserved for val (default 1000)")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    real_root = ws / "Datasets" / "real"

    if "cityscapes" in args.datasets:
        print("\n[Cityscapes]")
        if args.split in ("val", "both"):
            prepare_cityscapes(
                gt_dir  = real_root / "cityscapes" / "gtFine"     / "val",
                img_dir = real_root / "cityscapes" / "leftImg8bit" / "val",
                out_dir = real_root / "cityscapes",
            )
        if args.split in ("train", "both"):
            prepare_cityscapes_train(
                gt_dir  = real_root / "cityscapes" / "gtFine"     / "train",
                img_dir = real_root / "cityscapes" / "leftImg8bit" / "train",
                out_dir = real_root / "cityscapes",
            )

    if "kitti" in args.datasets:
        print("\n[KITTI]")
        if args.split in ("val", "both"):
            prepare_kitti(
                label_dir  = real_root / "kitti" / "training" / "label_2",
                image_dir  = real_root / "kitti" / "training" / "image_2",
                train_list = real_root / "kitti" / "kitti_train.txt",
                out_dir    = real_root / "kitti",
                val_size   = args.kitti_val_size,
            )
        if args.split in ("train", "both"):
            prepare_kitti_train(
                label_dir  = real_root / "kitti" / "training" / "label_2",
                image_dir  = real_root / "kitti" / "training" / "image_2",
                train_list = real_root / "kitti" / "kitti_train.txt",
                out_dir    = real_root / "kitti",
                val_size   = args.kitti_val_size,
            )

    print("\nDone.")
    if args.split in ("train", "both"):
        print("Train splits ready for Stage 2 adaptation.")
    if args.split in ("val", "both"):
        print("Val splits ready for Stage 1 baseline eval.")


if __name__ == "__main__":
    main()
