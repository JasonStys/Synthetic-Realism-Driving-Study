#!/usr/bin/env python3
"""
merge_l3_l4_coco.py — Merge L3 (RealDriveSim) + L4 (Generative) COCO manifests
into a single joint manifest for Variant E foundation training.

Usage:
    python phase1_model_training/scripts/merge_l3_l4_coco.py --workspace .

Output:
    Datasets/cache/btl/phase0_final/joint_l3_l4/train_coco.json
    (~15 078 images: 7 539 L3 + 7 539 L4)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

L3_COCO_PATH   = "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
L4_COCO_PATH   = "Datasets/cache/btl/phase0_final/generative_l4/train_coco.json"
OUT_COCO_PATH  = "Datasets/cache/btl/phase0_final/joint_l3_l4/train_coco.json"
EXPECTED_L3    = 7539
EXPECTED_L4    = 7539


def merge_coco(l3_path: Path, l4_path: Path, out_path: Path) -> None:
    log.info(f"Loading L3 manifest: {l3_path}")
    l3 = json.loads(l3_path.read_text())
    log.info(f"Loading L4 manifest: {l4_path}")
    l4 = json.loads(l4_path.read_text())

    # Validate categories match (BTL 3-class: car, pedestrian, truck)
    l3_cats = {c["name"] for c in l3["categories"]}
    l4_cats = {c["name"] for c in l4["categories"]}
    assert l3_cats == l4_cats, f"Category mismatch: L3={l3_cats}  L4={l4_cats}"
    assert l3_cats == {"car", "pedestrian", "truck"}, f"Unexpected categories: {l3_cats}"

    n_l3_images = len(l3["images"])
    n_l4_images = len(l4["images"])
    log.info(f"L3 images: {n_l3_images}   L4 images: {n_l4_images}")

    if n_l3_images != EXPECTED_L3:
        log.warning(f"Expected {EXPECTED_L3} L3 images, got {n_l3_images}")
    if n_l4_images != EXPECTED_L4:
        log.warning(f"Expected {EXPECTED_L4} L4 images, got {n_l4_images}")

    # Remap L4 image IDs and annotation IDs to avoid collision with L3
    l3_max_img_id = max(img["id"] for img in l3["images"])
    l3_max_ann_id = max((ann["id"] for ann in l3["annotations"]), default=0)

    l4_images: list[dict] = []
    id_map: dict[int, int] = {}
    for img in l4["images"]:
        new_id = img["id"] + l3_max_img_id + 1
        id_map[img["id"]] = new_id
        l4_images.append({**img, "id": new_id, "source": "l4_generative"})

    l4_annotations: list[dict] = []
    for ann in l4["annotations"]:
        new_ann_id  = ann["id"] + l3_max_ann_id + 1
        new_img_id  = id_map[ann["image_id"]]
        l4_annotations.append({**ann, "id": new_ann_id, "image_id": new_img_id})

    # Tag L3 images with source for provenance tracking
    l3_images = [{**img, "source": "l3_realdrivesim"} for img in l3["images"]]

    merged = {
        "info": {
            "description": "BTL++ Variant E — Joint L3 (RealDriveSim) + L4 (Generative) cohort",
            "version":     "3.0.0",
            "l3_images":   n_l3_images,
            "l4_images":   n_l4_images,
            "total_images": n_l3_images + n_l4_images,
        },
        "categories":  l3["categories"],
        "images":      l3_images + l4_images,
        "annotations": l3["annotations"] + l4_annotations,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2))

    n_total = len(merged["images"])
    n_anns  = len(merged["annotations"])
    log.info(f"Merged manifest written: {out_path}")
    log.info(f"  Total images     : {n_total}")
    log.info(f"  Total annotations: {n_anns}")
    log.info(f"  Avg anns/image   : {n_anns/n_total:.2f}")

    # Sanity: no duplicate image IDs
    ids = [img["id"] for img in merged["images"]]
    assert len(ids) == len(set(ids)), "Duplicate image IDs after merge!"
    log.info("  Image ID uniqueness: OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--l3-coco",   default=None,
                    help=f"Override L3 COCO path (default: {L3_COCO_PATH})")
    ap.add_argument("--l4-coco",   default=None,
                    help=f"Override L4 COCO path (default: {L4_COCO_PATH})")
    ap.add_argument("--out-coco",  default=None,
                    help=f"Override output path (default: {OUT_COCO_PATH})")
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    l3 = Path(args.l3_coco)  if args.l3_coco  else ws / L3_COCO_PATH
    l4 = Path(args.l4_coco)  if args.l4_coco  else ws / L4_COCO_PATH
    out = Path(args.out_coco) if args.out_coco else ws / OUT_COCO_PATH

    for p, name in [(l3, "L3"), (l4, "L4")]:
        if not p.is_file():
            log.error(f"{name} manifest not found: {p}")
            raise SystemExit(1)

    merge_coco(l3, l4, out)


if __name__ == "__main__":
    main()
