#!/usr/bin/env python3
"""
Export Synscapes or RealDriveSim (COCO JSON + images) → YOLO 3-class dataset for BTL.

Uses `train_coco.json` caches under Datasets/cache/ and images under Datasets/synthetic/…
(same layout as phase0 `tarConvert.py` / `three_way_notebook_main.py`).

Optional:
  --manifest  CSV from `sample_unified_volume.py` (columns relpath, abs_path) — keep only
              images whose **basename** matches a COCO `file_name` basename.
  --max-images  N  If no manifest: randomly subsample to N images (seed) that have ≥1
              mapped box after 3-class filter.

Usage:
  python phase1_model_training/scripts/export_coco_yolo.py --preset synscapes --out Datasets/cache/btl/synscapes_yolo
  python phase1_model_training/scripts/export_coco_yolo.py --preset realdrivesim --manifest path/to/manifest.csv

Requires: opencv-python (optional; only if you need to verify image exists — we use COCO w,h for coords)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_PM = Path(__file__).resolve().parents[1]
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

from src.class_mapping import map_label  # noqa: E402
from src.yolo_export import (  # noqa: E402
    bbox_coco_xywh_to_yolo_line,
    resolve_coco_image_path,
    write_dataset_yaml,
)

PRESETS = {
    "synscapes": {
        "coco": Path("Datasets/cache/synscapes_train_coco.json"),
        "img_root": Path("Datasets/synthetic/Synscapes"),
    },
    "realdrivesim": {
        "coco": Path("Datasets/cache/realdrivesim_train_coco.json"),
        "img_root": Path("Datasets/synthetic/RealDriveSim"),
    },
}


def load_manifest_basenames(manifest_path: Path) -> set[str]:
    out: set[str] = set()
    with open(manifest_path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            p = row.get("abs_path") or row.get("relpath") or next(iter(row.values()), "")
            if p:
                out.add(Path(p).name)
    return out


def build_category_map(data: dict, dataset_key: str) -> dict[int, int]:
    """COCO category_id → unified class id (0..2)."""
    m: dict[int, int] = {}
    for c in data.get("categories", []):
        cid = c["id"]
        name = str(c.get("name", ""))
        ml = map_label(dataset_key, name, drop_misc=True)
        if ml is not None:
            m[cid] = ml.unified_id
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description="COCO (Synscapes/RealDriveSim) → YOLO 3-class")
    ap.add_argument("--preset", choices=("synscapes", "realdrivesim"), help="Use default coco + img_root paths")
    ap.add_argument("--coco-json", type=Path, help="Override COCO JSON path")
    ap.add_argument("--img-root", type=Path, help="Override image root")
    ap.add_argument(
        "--dataset-key",
        choices=("synscapes", "realdrivesim"),
        default=None,
        help="Class mapping key (default: same as --preset; required if using --coco-json without --preset)",
    )
    ap.add_argument("--out", type=Path, required=True, help="YOLO dataset output root")
    ap.add_argument("--manifest", type=Path, default=None, help="CSV from sample_unified_volume.py")
    ap.add_argument("--max-images", type=int, default=0, help="Cap image count (0 = all matching manifest or all)")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.preset:
        pr = PRESETS[args.preset]
        coco_path = args.coco_json or pr["coco"]
        img_root = args.img_root or pr["img_root"]
        dkey = args.dataset_key or args.preset
    else:
        if not args.coco_json or not args.img_root:
            print("ERROR: use --preset synscapes|realdrivesim OR pass both --coco-json and --img-root", file=sys.stderr)
            return 1
        if args.dataset_key is None:
            print("ERROR: pass --dataset-key synscapes|realdrivesim when using custom --coco-json paths", file=sys.stderr)
            return 1
        coco_path = args.coco_json
        img_root = args.img_root
        dkey = args.dataset_key

    coco_path = coco_path.resolve()
    img_root = img_root.resolve()
    if not coco_path.is_file():
        print(f"ERROR: COCO JSON not found: {coco_path}", file=sys.stderr)
        return 1
    if not img_root.is_dir():
        print(f"ERROR: Image root not found: {img_root}", file=sys.stderr)
        return 1

    with open(coco_path, encoding="utf-8") as f:
        data = json.load(f)

    cat_map = build_category_map(data, dkey)
    if not cat_map:
        print("ERROR: No categories mapped to 3-class — check COCO category names vs class_mapping.py", file=sys.stderr)
        return 1

    ann_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        cid = ann.get("category_id")
        if cid in cat_map and "bbox" in ann and len(ann["bbox"]) == 4:
            ann_by_img[ann["image_id"]].append(ann)

    images = list(data.get("images", []))
    allowed_bases: set[str] | None = None
    if args.manifest:
        allowed_bases = load_manifest_basenames(args.manifest.resolve())
        print("Manifest basenames:", len(allowed_bases))

    candidates: list[dict] = []
    for im in images:
        fn = im.get("file_name", "")
        base = Path(fn).name
        if allowed_bases is not None and base not in allowed_bases:
            continue
        iid = im["id"]
        if not ann_by_img.get(iid):
            continue
        p = resolve_coco_image_path(img_root, fn)
        if not p.is_file():
            continue
        candidates.append(im)

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    if args.max_images and args.max_images > 0:
        candidates = candidates[: min(args.max_images, len(candidates))]

    if not candidates:
        print("ERROR: No images with labels + existing files after filters.", file=sys.stderr)
        return 1

    n = len(candidates)
    n_val = max(1, int(round(n * args.val_fraction))) if n > 1 else 0
    if n_val >= n:
        n_val = max(1, n - 1) if n > 1 else 0
    val_set = {candidates[i]["id"] for i in range(n_val)}
    train_ims = [im for im in candidates if im["id"] not in val_set]
    val_ims = [im for im in candidates if im["id"] in val_set]

    out = args.out.resolve()
    for split, lst in (("train", train_ims), ("val", val_ims)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"boxes": 0, "written": 0, "skipped": 0}

    def write_split(im: dict, split: str) -> None:
        fn = im.get("file_name", "")
        src = resolve_coco_image_path(img_root, fn)
        iw, ih = int(im.get("width", 0)), int(im.get("height", 0))
        if iw <= 0 or ih <= 0:
            stats["skipped"] += 1
            return
        iid = im["id"]
        lines: list[str] = []
        for ann in ann_by_img.get(iid, []):
            x, y, bw, bh = ann["bbox"]
            cid = cat_map[ann["category_id"]]
            line = bbox_coco_xywh_to_yolo_line(x, y, bw, bh, iw, ih, cid)
            if line:
                lines.append(line)
                stats["boxes"] += 1
        if not lines:
            stats["skipped"] += 1
            return
        stem = Path(fn).stem
        ext = Path(fn).suffix or ".png"
        dst_name = f"{stem}{ext}"
        dst = out / "images" / split / dst_name
        shutil.copy2(src, dst)
        lab = out / "labels" / split / f"{stem}.txt"
        lab.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["written"] += 1

    for im in train_ims:
        write_split(im, "train")
    for im in val_ims:
        write_split(im, "val")

    write_dataset_yaml(out)
    print("COCO:", coco_path)
    print("Images root:", img_root)
    print("Dataset key:", dkey)
    print("Exported images:", stats["written"], "| boxes:", stats["boxes"], "| skipped:", stats["skipped"])
    print("train:", len(train_ims), "val:", len(val_ims))
    print("Wrote:", out / "dataset.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
