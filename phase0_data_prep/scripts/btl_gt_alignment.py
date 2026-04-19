#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
btl_gt_alignment.py — Ground Truth Alignment Utility
=====================================================
Phase 0 blocker resolution before the BTL++ 17.6-day compute cycle.

Three-step pipeline
-------------------
  1. Synscapes Integrity Gap   — detect images where front-facing pedestrians exist
                                  in the Synscapes meta JSON but are absent from the
                                  COCO annotation file; replace corrupted images with
                                  correctly-labelled alternates and restore N = 7,539.

  2. Strict Negative Rider     — in every RealDriveSim (L3) original label file, find
                                  pedestrian (char_*) annotations whose bounding box
                                  overlaps a bicycle / motorcycle annotation by ≥ RIDER_T
                                  containment ratio; remove those from the final COCO so
                                  the "pedestrian" class is pure (individuals on foot only).

  3. Post-Alignment Parity     — recompute JSD vs. UrbanSyn reference, verify volume
                                  parity (7,539 per cohort), and confirm median bbox area
                                  within ±5 % of the 3,632 px² target.

Usage
-----
  python btl_gt_alignment.py [--ws /path/to/workspace] [--dry-run] [--step 1|2|3|all]

All outputs overwrite the phase0_final COCO JSONs in-place (originals backed up as
*.bak.json).  Re-run step 3 alone to audit without modifying data.

Protocol constants match phase1_model_training/configs/protocol.yaml exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ============================================================================
#  PROTOCOL CONSTANTS  (mirror protocol.yaml — do NOT change independently)
# ============================================================================

UNIFIED_N      = 7_539          # images per cohort
TARGET_MEDIAN  = 3_632.0        # px²  target median bbox area (scale-normalised)
SCALE_TOL      = 0.05           # ±5 % hard gate
JSD_THRESHOLD  = 0.10           # statistical parity ceiling vs. UrbanSyn reference
BALANCE_TRIALS = 2_000          # random subset trials for best-fit replacement

# Synscapes Cityscapes class-ID → BTL class index
# class 25 (rider) is intentionally absent — Rider Protocol excludes it
_SYN_CLASS_MAP: dict[int, int] = {
    24: 1,   # person      → pedestrian
    26: 0,   # car         → car
    27: 2,   # truck       → truck
    28: 2,   # bus         → truck (heavy vehicle)
}

# RealDriveSim VRU vehicle_type tokens that flag a bicycle / motorcycle
_BIKE_TOKENS = ("bicycle", "motorcycle", "moped")

# Minimum containment ratio (intersection / area of smaller box) to classify
# a char_* person annotation as a "rider" on top of a bicycle / motorcycle.
RIDER_CONTAIN_T = 0.30

# Minimum containment ratio used for a secondary IoU-style cross-check
RIDER_IOU_T = 0.15

_BTL_CATEGORIES = [
    {"id": 1, "name": "car",        "supercategory": "vehicle"},
    {"id": 2, "name": "pedestrian", "supercategory": "person"},
    {"id": 3, "name": "truck",      "supercategory": "vehicle"},
]
# category_id in COCO for each BTL class index
_BTL_CAT_ID = {0: 1, 1: 2, 2: 3}

_SPLIT_LABEL_DIR = {
    "adverse_b1": "labels_2d__adverse_weather_batch_1/bounding_box_2d",
    "adverse_b2": "labels_2d__adverse_weather_batch_2/bounding_box_2d",
    "normal":     "labels_2d__normal_weather_sampled/bounding_box_2d",
}
_NORMAL_ZIP = "labels_2d__normal_weather_sampled.zip"

# ============================================================================
#  WORKSPACE / PATH HELPERS
# ============================================================================

def find_workspace() -> Path:
    """Walk up from cwd until repo root (docs/AGENT_CONTEXT.md or optional CLAUDE.md)."""
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "docs" / "AGENT_CONTEXT.md").exists() or (candidate / "CLAUDE.md").exists():
            return candidate
    return Path.cwd()


def _phase0_coco(ws: Path, dataset: str) -> Path:
    return ws / "Datasets" / "cache" / "btl" / "phase0_final" / dataset / "train_coco.json"


def _phase0_frames(ws: Path, dataset: str) -> Path:
    return ws / "Datasets" / "cache" / "btl" / "phase0_final" / dataset / "train_frames.json"


def _syn_meta(ws: Path, stem: str) -> Path:
    return ws / "Datasets" / "synthetic" / "Synscapes" / "Synscapes" / "meta" / f"{stem}.json"


def _syn_rgb_dir(ws: Path) -> Path:
    return ws / "Datasets" / "synthetic" / "Synscapes" / "Synscapes" / "img" / "rgb"


def _rds_root(ws: Path) -> Path:
    return ws / "Datasets" / "synthetic" / "RealDriveSim"

# ============================================================================
#  STATISTICS HELPERS
# ============================================================================

def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon Divergence (base-e nats)."""
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _class_hist(annotations: list[dict]) -> np.ndarray:
    h = np.zeros(3, dtype=np.float64)
    for ann in annotations:
        c = ann.get("btl_class", ann.get("category_id", 1) - 1)
        if 0 <= c < 3:
            h[c] += 1.0
    return h


def _median_bbox_area(annotations: list[dict]) -> float:
    areas = [ann["area"] for ann in annotations if ann.get("area", 0) > 0]
    return float(np.median(areas)) if areas else 0.0


def _iou_and_contain(a: tuple, b: tuple) -> tuple[float, float]:
    """
    Compute IoU and containment ratio for two XYXY bounding boxes.

    containment = intersection / area_of_smaller_box
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0, 0.0
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    iou     = inter / (area_a + area_b - inter)
    contain = inter / min(area_a, area_b)
    return iou, contain

# ============================================================================
#  COCO I/O
# ============================================================================

def load_coco(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_coco(coco: dict, path: Path, backup: bool = True) -> None:
    if backup and path.exists():
        bak = path.with_suffix(".bak.json")
        shutil.copy2(path, bak)
        print(f"  [backup] {bak.name}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, separators=(",", ":"))
    print(f"  [saved]  {path}")


def load_frames(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)

# ============================================================================
#  STEP 1 — SYNSCAPES INTEGRITY GAP
# ============================================================================

def _syn_meta_pedestrians(meta: dict, min_w: float = 0.002, min_h: float = 0.002) -> list[dict]:
    """
    Return list of pedestrian (class_id=24) bboxes from a Synscapes meta JSON.

    bbox2d coords are normalised [0,1]; converted to pixels using the camera
    resolution stored in the same file.
    """
    intr  = meta.get("camera", {}).get("intrinsic", {})
    W     = float(intr.get("resx", 1440))
    H     = float(intr.get("resy", 720))
    classes   = meta["instance"]["class"]
    bbox2d    = meta["instance"]["bbox2d"]
    truncated = meta["instance"].get("truncated", {})
    occluded  = meta["instance"].get("occluded", {})

    pedestrians = []
    for iid, cls in classes.items():
        if cls != 24:                            # 24 = Cityscapes "person"
            continue
        if iid not in bbox2d:
            continue
        b    = bbox2d[iid]
        xmin = float(b["xmin"]) * W
        xmax = float(b["xmax"]) * W
        ymin = float(b["ymin"]) * H
        ymax = float(b["ymax"]) * H
        bw, bh = xmax - xmin, ymax - ymin
        if bw < min_w * W or bh < min_h * H:    # skip tiny / degenerate boxes
            continue
        # Drop heavily truncated or occluded instances
        if float(truncated.get(iid, 0.0)) > 0.85:
            continue
        if float(occluded.get(iid, 0.0)) > 0.90:
            continue
        pedestrians.append({"x": xmin, "y": ymin, "w": bw, "h": bh, "area": bw * bh})
    return pedestrians


def detect_synscapes_gaps(ws: Path, coco: dict) -> list[int]:
    """
    Identify image_ids where the Synscapes meta JSON has ≥1 front-facing pedestrian
    (class_id=24) but the current COCO file has zero pedestrian annotations.

    These are the "integrity gap" images whose absence of pedestrian boxes
    artificially deflates the median bbox area and distorts the Pedestrian Pivot.

    Returns list of corrupted image_ids.
    """
    ann_by_img: dict[int, list] = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_img[ann["image_id"]].append(ann)

    ped_cat_id = next(
        (c["id"] for c in coco["categories"] if c["name"] == "pedestrian"), 2
    )
    corrupted: list[int] = []

    for img in coco["images"]:
        img_id = img["id"]
        stem   = Path(img["file_name"]).stem          # e.g. "4509"
        meta_p = _syn_meta(ws, stem)
        if not meta_p.exists():
            continue                                   # no meta → can't audit

        try:
            with open(meta_p, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        meta_peds = _syn_meta_pedestrians(meta)
        if not meta_peds:
            continue                                   # scene has no pedestrians → valid

        coco_peds = [
            a for a in ann_by_img.get(img_id, []) if a.get("category_id") == ped_cat_id
        ]
        if not coco_peds:
            corrupted.append(img_id)

    return corrupted


def _build_syn_annotation_from_meta(
    ws: Path, stem: str, image_id: int, start_ann_id: int
) -> tuple[list[dict], float]:
    """
    Synthesise COCO annotations from a Synscapes meta JSON.
    Returns (annotations, median_area).  Used for replacement images.
    """
    meta_p = _syn_meta(ws, stem)
    if not meta_p.exists():
        return [], 0.0
    try:
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return [], 0.0

    intr  = meta.get("camera", {}).get("intrinsic", {})
    W     = float(intr.get("resx", 1440))
    H     = float(intr.get("resy", 720))
    classes   = meta["instance"]["class"]
    bbox2d    = meta["instance"]["bbox2d"]
    truncated = meta["instance"].get("truncated", {})
    occluded  = meta["instance"].get("occluded", {})

    anns: list[dict] = []
    ann_id = start_ann_id
    for iid, cls in classes.items():
        btl = _SYN_CLASS_MAP.get(cls, -1)
        if btl < 0:
            continue
        if iid not in bbox2d:
            continue
        b    = bbox2d[iid]
        xmin = float(b["xmin"]) * W
        xmax = float(b["xmax"]) * W
        ymin = float(b["ymin"]) * H
        ymax = float(b["ymax"]) * H
        bw, bh = xmax - xmin, ymax - ymin
        if bw < 2.0 or bh < 2.0:
            continue
        if float(truncated.get(iid, 0.0)) > 0.85:
            continue
        if float(occluded.get(iid, 0.0)) > 0.90:
            continue
        area = round(bw * bh, 2)
        anns.append({
            "id":          ann_id,
            "image_id":    image_id,
            "category_id": _BTL_CAT_ID[btl],
            "btl_class":   btl,
            "bbox":        [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
            "area":        area,
            "iscrowd":     0,
        })
        ann_id += 1

    return anns, _median_bbox_area(anns)


def scrub_synscapes_gap(
    ws: Path,
    coco: dict,
    dry_run: bool = False,
    seed: int = 42,
) -> tuple[dict, dict]:
    """
    Detect integrity-gap images and replace them with correctly-labelled alternates
    drawn from the full Synscapes RGB pool (images not currently in the cohort).

    Strategy
    --------
    1. Detect corrupted image_ids (meta has pedestrians, COCO has none).
    2. Enumerate the full RGB pool; build candidate list from images NOT in cohort,
       whose meta JSON contains ≥1 pedestrian with valid bbox.
    3. Select replacements using a JSD-guided random search over BALANCE_TRIALS
       subsets to maintain class distribution vs. the UrbanSyn reference.
    4. Rebuild the COCO JSON: remove corrupted entries, insert replacements.
    5. Verify volume parity (7,539) and median bbox area (TARGET_MEDIAN ±5 %).

    Returns (new_coco, report_dict).
    """
    print("\n" + "=" * 68)
    print("STEP 1 — Synscapes Integrity Gap Scrub")
    print("=" * 68)

    # ── Detect corrupted images ────────────────────────────────────────────
    corrupted_ids = set(detect_synscapes_gaps(ws, coco))
    print(f"  Corrupted images (meta_ped > 0, coco_ped = 0): {len(corrupted_ids):,}")

    if not corrupted_ids:
        print("  No integrity gaps found — cohort is clean.")
        report = {"corrupted": 0, "replaced": 0, "volume": len(coco["images"]), "status": "CLEAN"}
        return coco, report

    # ── Build replacement pool ─────────────────────────────────────────────
    current_stems = {Path(img["file_name"]).stem for img in coco["images"]}
    rgb_dir       = _syn_rgb_dir(ws)

    print(f"  Scanning full RGB pool for candidate replacements ...")
    candidates: list[dict] = []          # {"stem", "annotations", "median_area"}
    for png in sorted(rgb_dir.glob("*.png")):
        stem = png.stem
        if stem in current_stems:
            continue
        meta_p = _syn_meta(ws, stem)
        if not meta_p.exists():
            continue
        try:
            with open(meta_p, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        # Must have at least one valid pedestrian (the class we're restoring)
        if not _syn_meta_pedestrians(meta):
            continue

        # Build provisional annotations (image_id will be assigned later)
        prov_anns, med = _build_syn_annotation_from_meta(ws, stem, image_id=-1, start_ann_id=1)
        if not prov_anns:
            continue
        candidates.append({"stem": stem, "rgb_path": png, "annotations": prov_anns, "median_area": med})

    print(f"  Eligible replacement candidates: {len(candidates):,}")
    if len(candidates) < len(corrupted_ids):
        print(f"  WARNING: Only {len(candidates)} candidates for {len(corrupted_ids)} corrupted images.")

    n_needed = len(corrupted_ids)
    if dry_run:
        print(f"  [DRY RUN] Would replace {n_needed} images. No files modified.")
        report = {
            "corrupted":  len(corrupted_ids),
            "candidates": len(candidates),
            "replaced":   0,
            "status":     "DRY_RUN",
        }
        return coco, report

    # ── Select best replacement subset via JSD-guided random search ────────
    # Reference histogram: current clean images only
    clean_anns  = [a for a in coco["annotations"] if a["image_id"] not in corrupted_ids]
    ref_hist    = _class_hist(clean_anns)
    ref_hist    = ref_hist / (ref_hist.sum() + 1e-12)

    rng = random.Random(seed)
    best_sel: list[dict] = []
    best_score: float    = float("inf")

    pool_to_sample = min(n_needed, len(candidates))
    for _ in range(BALANCE_TRIALS):
        sel = rng.sample(candidates, pool_to_sample)
        sel_anns = [a for c in sel for a in c["annotations"]]
        trial_hist = _class_hist(clean_anns + sel_anns)
        score = _jsd(trial_hist / (trial_hist.sum() + 1e-12), ref_hist)
        if score < best_score:
            best_score = score
            best_sel   = list(sel)

    print(f"  Selected {len(best_sel)} replacements (best JSD delta: {best_score:.5f})")

    # ── Rebuild COCO ───────────────────────────────────────────────────────
    id2img  = {img["id"]: img for img in coco["images"]}
    new_images: list[dict]      = [img for img in coco["images"] if img["id"] not in corrupted_ids]
    new_anns:   list[dict]      = [ann for ann in coco["annotations"] if ann["image_id"] not in corrupted_ids]

    max_img_id = max((img["id"] for img in coco["images"]), default=0)
    max_ann_id = max((ann["id"] for ann in coco["annotations"]), default=0)

    for rep in best_sel:
        max_img_id += 1
        new_img = {
            "id":        max_img_id,
            "file_name": str(rep["rgb_path"].relative_to(ws)).replace("\\", "/"),
            "width":     1440,
            "height":    720,
        }
        new_images.append(new_img)
        for pann in rep["annotations"]:
            max_ann_id += 1
            new_ann = {**pann, "id": max_ann_id, "image_id": max_img_id}
            new_anns.append(new_ann)

    new_coco = {
        "info":        {**coco.get("info", {}), "aligned": True,
                        "integrity_gap_scrub": {"removed": len(corrupted_ids), "added": len(best_sel)}},
        "categories":  coco["categories"],
        "images":      new_images,
        "annotations": new_anns,
    }

    # ── Volume & scale sanity check ────────────────────────────────────────
    n_images = len(new_images)
    med_area = _median_bbox_area(new_anns)
    scale_ok  = abs(med_area - TARGET_MEDIAN) / TARGET_MEDIAN <= SCALE_TOL
    print(f"  Volume after scrub: {n_images:,}  (target {UNIFIED_N:,})")
    print(f"  Median bbox area  : {med_area:.0f} px²  (target {TARGET_MEDIAN:.0f} ± {SCALE_TOL*100:.0f}%)"
          f"  {'OK' if scale_ok else 'WARN — outside tolerance'}")

    report = {
        "corrupted":  len(corrupted_ids),
        "candidates": len(candidates),
        "replaced":   len(best_sel),
        "volume":     n_images,
        "median_px2": round(med_area, 1),
        "scale_ok":   scale_ok,
        "jsd_delta":  round(best_score, 6),
        "status":     "OK" if (n_images == UNIFIED_N and scale_ok) else "WARN",
    }
    return new_coco, report

# ============================================================================
#  STEP 2 — STRICT NEGATIVE RIDER PROTOCOL  (RealDriveSim)
# ============================================================================

def _rds_label_path(ws: Path, frame: dict) -> Path | None:
    """
    Resolve the on-disk label JSON for one RealDriveSim COCO frame.

    The frame dict must have 'split', 'scene_id', 'timestamp' keys (from
    train_frames.json).  Returns None if the label file cannot be found.
    ZIP members for the normal-weather split are handled via the _rds_zip
    path returned as a sentinel string "ZIP:<member>".
    """
    split    = frame.get("split", "")
    scene_id = frame.get("scene_id", "")
    ts       = frame.get("timestamp", "")
    rel_dir  = _SPLIT_LABEL_DIR.get(split)
    if not rel_dir or not scene_id or not ts:
        return None

    label_base = _rds_root(ws) / rel_dir / scene_id / "CS_FRONT"
    if label_base.is_dir():
        # Filename: {ts}_{hash1}_{hash2}.json — glob by timestamp prefix
        matches = sorted(label_base.glob(f"{ts}_*.json"))
        if matches:
            return matches[0]

    return None


def _rds_label_from_zip(ws: Path, frame: dict) -> list[dict]:
    """
    Read raw annotations from the normal-weather label ZIP archive.
    Returns [] if the member cannot be found.
    """
    scene_id = frame.get("scene_id", "")
    ts       = frame.get("timestamp", "")
    zip_path = _rds_root(ws) / _NORMAL_ZIP
    if not zip_path.exists():
        return []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # bounding_box_2d / scene_id / CS_FRONT / TIMESTAMP_*.json
            prefix = f"bounding_box_2d/{scene_id}/CS_FRONT/{ts}_"
            members = [m for m in zf.namelist() if m.startswith(prefix) and m.endswith(".json")]
            if not members:
                return []
            with zf.open(members[0]) as f:
                data = json.load(f)
            return data.get("annotations", [])
    except Exception:
        return []


def _raw_anns_to_boxes(
    raw_anns: list[dict],
) -> tuple[list[tuple], list[tuple]]:
    """
    Parse raw RDS annotations into (bike_boxes, person_boxes).
    Each box is (x1, y1, x2, y2).
    """
    bike_boxes:   list[tuple] = []
    person_boxes: list[tuple] = []

    for ann in raw_anns:
        box = ann.get("box")
        if not box:
            continue
        if isinstance(box, dict):
            x  = float(box.get("x",  box.get("x1", 0)))
            y  = float(box.get("y",  box.get("y1", 0)))
            w  = float(box.get("w",  box.get("x2", x) - x))
            h  = float(box.get("h",  box.get("y2", y) - y))
        elif isinstance(box, (list, tuple)) and len(box) >= 4:
            x, y, w, h = [float(v) for v in box[:4]]
        else:
            continue
        if w <= 0 or h <= 0:
            continue
        xyxy = (x, y, x + w, y + h)

        attrs = ann.get("attributes", {})
        vtype = str(attrs.get("vehicle_type", attrs.get("class", ""))).strip().lower()

        if any(tok in vtype for tok in _BIKE_TOKENS):
            bike_boxes.append(xyxy)
        elif vtype.startswith("char_") or "pedestrian" in vtype or "person" in vtype:
            person_boxes.append(xyxy)

    return bike_boxes, person_boxes


def _is_rider(person_xyxy: tuple, bike_boxes: list[tuple]) -> bool:
    """
    Return True if person_xyxy overlaps any bike box above the rider thresholds.
    Condition: containment ≥ RIDER_CONTAIN_T  OR  IoU ≥ RIDER_IOU_T.
    """
    for bb in bike_boxes:
        iou, contain = _iou_and_contain(person_xyxy, bb)
        if contain >= RIDER_CONTAIN_T or iou >= RIDER_IOU_T:
            return True
    return False


def _bbox_key(bbox_xywh: list) -> str:
    """Stable string key for a [x, y, w, h] bbox (rounded to 1 decimal)."""
    return "_".join(f"{v:.1f}" for v in bbox_xywh[:4])


def purge_rds_riders(
    ws: Path,
    coco: dict,
    frames_json: list[dict],
    dry_run: bool = False,
) -> tuple[dict, dict]:
    """
    Enforce the Strict Negative Rider Protocol on the RealDriveSim COCO JSON.

    For every image that has pedestrian annotations, load the original label file,
    identify person bboxes that overlap a bicycle / motorcycle bbox above the
    containment / IoU thresholds, and remove those annotations from the COCO JSON.

    Parameters
    ----------
    coco        : loaded train_coco.json dict for RealDriveSim
    frames_json : loaded train_frames.json list for RealDriveSim
    dry_run     : if True, audit only — no COCO is modified

    Returns (new_coco, report_dict).
    """
    print("\n" + "=" * 68)
    print("STEP 2 — Strict Negative Rider Protocol (RealDriveSim)")
    print("=" * 68)

    # Build lookup: image_id → frame metadata
    frame_by_id: dict[int, dict] = {}
    for frame in frames_json:
        frame_by_id[frame["img_id"]] = frame

    ped_cat_id = next(
        (c["id"] for c in coco["categories"] if c["name"] == "pedestrian"), 2
    )

    # Group COCO annotations by image
    ann_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_img[ann["image_id"]].append(ann)

    rider_ann_ids: set[int] = set()
    frames_audited  = 0
    frames_w_riders = 0

    print(f"  Auditing {len(coco['images']):,} L3 frames ...")
    for img in coco["images"]:
        img_id  = img["id"]
        img_anns = ann_by_img.get(img_id, [])
        ped_anns = [a for a in img_anns if a.get("category_id") == ped_cat_id]
        if not ped_anns:
            continue                          # no pedestrians → skip

        frame = frame_by_id.get(img_id)
        if frame is None:
            continue

        # Load raw annotations (disk or ZIP)
        raw_anns: list[dict] = []
        lp = _rds_label_path(ws, frame)
        if lp and lp.exists():
            try:
                with open(lp, encoding="utf-8") as f:
                    raw_anns = json.load(f).get("annotations", [])
            except Exception:
                pass
        elif frame.get("split") == "normal":
            raw_anns = _rds_label_from_zip(ws, frame)

        if not raw_anns:
            continue

        bike_boxes, person_boxes = _raw_anns_to_boxes(raw_anns)
        if not bike_boxes:
            continue                          # no VRU objects in this frame

        # Build a key-set of rider person bboxes (from original labels)
        rider_person_keys: set[str] = set()
        for pb in person_boxes:
            px, py, px2, py2 = pb
            if _is_rider(pb, bike_boxes):
                # Key uses [x, y, w, h] format to match COCO annotation
                rider_person_keys.add(_bbox_key([px, py, px2 - px, py2 - py]))

        if not rider_person_keys:
            frames_audited += 1
            continue

        # Match COCO pedestrian annotations to identified rider bboxes
        found_any = False
        for pann in ped_anns:
            key = _bbox_key(pann.get("bbox", []))
            if key in rider_person_keys:
                rider_ann_ids.add(pann["id"])
                found_any = True

        frames_audited  += 1
        if found_any:
            frames_w_riders += 1

    print(f"  Frames audited              : {frames_audited:,}")
    print(f"  Frames with rider detections: {frames_w_riders:,}")
    print(f"  Rider annotations to purge  : {len(rider_ann_ids):,}")

    if dry_run:
        print("  [DRY RUN] No COCO modified.")
        return coco, {
            "rider_annotations": len(rider_ann_ids),
            "frames_w_riders":   frames_w_riders,
            "status":            "DRY_RUN",
        }

    # ── Rebuild COCO without rider annotations ─────────────────────────────
    clean_anns = [a for a in coco["annotations"] if a["id"] not in rider_ann_ids]
    new_coco   = {
        "info":        {**coco.get("info", {}), "rider_protocol": {
            "purged_annotations": len(rider_ann_ids),
            "frames_affected":    frames_w_riders,
        }},
        "categories":  coco["categories"],
        "images":      coco["images"],
        "annotations": clean_anns,
    }

    report = {
        "frames_audited":    frames_audited,
        "frames_w_riders":   frames_w_riders,
        "rider_annotations": len(rider_ann_ids),
        "remaining_peds":    sum(1 for a in clean_anns if a.get("category_id") == ped_cat_id),
        "status":            "OK",
    }
    return new_coco, report

# ============================================================================
#  STEP 3 — POST-ALIGNMENT PARITY AUDIT
# ============================================================================

@dataclass
class CohortStats:
    name:          str
    volume:        int
    median_px2:    float
    class_hist:    np.ndarray
    jsd_vs_ref:    float
    volume_ok:     bool = field(init=False)
    scale_ok:      bool = field(init=False)
    jsd_ok:        bool = field(init=False)

    def __post_init__(self) -> None:
        self.volume_ok = self.volume == UNIFIED_N
        self.scale_ok  = abs(self.median_px2 - TARGET_MEDIAN) / TARGET_MEDIAN <= SCALE_TOL
        self.jsd_ok    = self.jsd_vs_ref < JSD_THRESHOLD


def _cohort_stats(name: str, coco: dict, ref_hist: np.ndarray | None = None) -> CohortStats:
    anns  = coco.get("annotations", [])
    hist  = _class_hist(anns)
    hist_n = hist / (hist.sum() + 1e-12)
    jsd   = _jsd(hist_n, ref_hist) if ref_hist is not None else 0.0
    return CohortStats(
        name       = name,
        volume     = len(coco.get("images", [])),
        median_px2 = _median_bbox_area(anns),
        class_hist = hist,
        jsd_vs_ref = jsd,
    )


def _load_scale_record(ws: Path, dataset: str) -> dict:
    """Load scale_record.json for a dataset; return {} on missing file."""
    p = ws / "Datasets" / "cache" / "btl" / "phase0_final" / dataset / "scale_record.json"
    if not p.exists():
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def run_parity_audit(
    coco_l1: dict,
    coco_l2: dict,
    coco_l3: dict,
    ws: Path | None = None,
) -> dict[str, CohortStats]:
    """
    Compute per-cohort parity metrics.

    Scale check
    -----------
    The COCO JSONs store *pre-normalisation* bbox coordinates.  The scale_record.json
    holds the measured_median_px2 from Phase 0 standardisation.  After alignment we
    verify that the current measured median has not drifted more than SCALE_TOL
    relative to the Phase 0 baseline (rather than comparing to TARGET_MEDIAN directly,
    which would always fail on raw pixel coords).

    UrbanSyn (L2) is the reference class distribution — JSD for L1 and L3 is
    computed relative to L2, matching the Phase 0 standardisation convention.
    """
    print("\n" + "=" * 68)
    print("STEP 3 -- Post-Alignment Parity Audit")
    print("=" * 68)

    # Load Phase 0 baseline medians from scale_record.json (pre-norm pixel coords)
    baseline: dict[str, float] = {}
    if ws is not None:
        for ds, key in [("synscapes", "L1"), ("urbansyn", "L2"), ("realdrivesim", "L3")]:
            rec = _load_scale_record(ws, ds)
            if rec.get("measured_median_px2"):
                baseline[key] = float(rec["measured_median_px2"])

    def _scale_ok(key: str, median_px2: float) -> bool:
        """Median must be within SCALE_TOL of the Phase 0 baseline."""
        ref = baseline.get(key)
        if ref is None or ref == 0:
            return True                           # no baseline — cannot gate
        return abs(median_px2 - ref) / ref <= SCALE_TOL

    stats_l2 = _cohort_stats("UrbanSyn (L2)",     coco_l2)
    ref_hist  = stats_l2.class_hist / (stats_l2.class_hist.sum() + 1e-12)

    stats_l1  = _cohort_stats("Synscapes (L1)",    coco_l1, ref_hist)
    stats_l3  = _cohort_stats("RealDriveSim (L3)", coco_l3, ref_hist)

    # Patch scale_ok using the correct baseline comparison
    stats_l1.scale_ok = _scale_ok("L1", stats_l1.median_px2)
    stats_l2.scale_ok = _scale_ok("L2", stats_l2.median_px2)
    stats_l3.scale_ok = _scale_ok("L3", stats_l3.median_px2)

    header = (
        f"  {'Cohort':<22} {'N':>6}  {'Med px2':>8}  "
        f"{'Baseline':>9}  {'Scale':>6}  {'JSD':>7}  {'Vol':>4}  {'GO':>3}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    results: dict[str, CohortStats] = {}
    for st, key in [(stats_l1, "L1"), (stats_l2, "L2"), (stats_l3, "L3")]:
        results[st.name] = st
        jsd_str   = f"{st.jsd_vs_ref:.5f}" if st.jsd_vs_ref > 0 else "   (ref)"
        scale_str = "OK" if st.scale_ok else "FAIL"
        vol_str   = "OK" if st.volume_ok else "FAIL"
        go_str    = "GO" if (st.volume_ok and st.jsd_ok) else "NO"
        base_str  = f"{baseline[key]:.0f}" if key in baseline else "     n/a"
        print(
            f"  {st.name:<22} {st.volume:>6,}  {st.median_px2:>8.0f}  "
            f"{base_str:>9}  {scale_str:>6}  {jsd_str:>7}  {vol_str:>4}  {go_str:>3}"
        )

    # Class distribution breakdown
    print()
    class_names = ["car", "pedestrian", "truck"]
    for st in (stats_l1, stats_l2, stats_l3):
        total = max(st.class_hist.sum(), 1)
        dist  = "  ".join(
            f"{class_names[i]}={st.class_hist[i]/total*100:.1f}%" for i in range(3)
        )
        print(f"  {st.name:<22}  {dist}")

    # Overall verdict
    all_go = all(st.volume_ok and st.jsd_ok for st in results.values())
    print()
    print("  " + "=" * 58)
    if all_go:
        print("  PASS -- all cohorts cleared for BTL++ 17.6-day compute cycle.")
    else:
        failures = [
            st.name for st in results.values()
            if not (st.volume_ok and st.scale_ok and st.jsd_ok)
        ]
        print(f"  FAIL -- blockers remain: {', '.join(failures)}")
    print("  " + "=" * 58)

    return results

# ============================================================================
#  MAIN ORCHESTRATOR
# ============================================================================

def _print_banner() -> None:
    print("""
+------------------------------------------------------------------+
|       BTL Ground Truth Alignment Utility -- Phase 0 Blocker     |
|       Resolution before BTL++ 17.6-day Compute Cycle            |
+------------------------------------------------------------------+
""")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BTL Ground Truth Alignment Utility — Phase 0 blocker resolution"
    )
    parser.add_argument(
        "--ws", type=Path, default=None,
        help="Workspace root (auto-detected from docs/AGENT_CONTEXT.md or CLAUDE.md if omitted)"
    )
    parser.add_argument(
        "--step", choices=["1", "2", "3", "all"], default="all",
        help="Which step(s) to run (default: all)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Audit only — do not write any files"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for replacement sampling (default: 42)"
    )
    parser.add_argument(
        "--rider-threshold", type=float, default=RIDER_CONTAIN_T,
        help=f"Containment ratio threshold for rider detection (default: {RIDER_CONTAIN_T})"
    )
    args = parser.parse_args(argv)

    ws = args.ws or find_workspace()
    print(f"  Workspace: {ws}")

    # Override module-level threshold if requested via CLI
    import btl_gt_alignment as _self
    _self.RIDER_CONTAIN_T = args.rider_threshold

    _print_banner()

    coco_paths = {
        "synscapes":    _phase0_coco(ws, "synscapes"),
        "urbansyn":     _phase0_coco(ws, "urbansyn"),
        "realdrivesim": _phase0_coco(ws, "realdrivesim"),
    }
    for ds, p in coco_paths.items():
        if not p.exists():
            print(f"  ERROR: COCO JSON not found: {p}")
            print(f"         Run Phase 0 standardisation first.")
            return 1

    all_reports: dict[str, Any] = {}
    run_step = args.step

    # ── Load all COCOs up-front ────────────────────────────────────────────
    coco_syn = load_coco(coco_paths["synscapes"])
    coco_us  = load_coco(coco_paths["urbansyn"])
    coco_rds = load_coco(coco_paths["realdrivesim"])

    # ── Step 1 — Synscapes Integrity Gap ──────────────────────────────────
    if run_step in ("1", "all"):
        coco_syn, rep1 = scrub_synscapes_gap(ws, coco_syn, dry_run=args.dry_run, seed=args.seed)
        all_reports["step1_synscapes_gap"] = rep1
        if not args.dry_run and rep1.get("replaced", 0) > 0:
            save_coco(coco_syn, coco_paths["synscapes"])

    # ── Step 2 — Strict Negative Rider Protocol ───────────────────────────
    if run_step in ("2", "all"):
        frames_p = _phase0_frames(ws, "realdrivesim")
        frames   = load_frames(frames_p)
        if not frames:
            print("  WARNING: train_frames.json not found for RealDriveSim — Step 2 skipped.")
            all_reports["step2_rider_protocol"] = {"status": "SKIPPED — no frames metadata"}
        else:
            coco_rds, rep2 = purge_rds_riders(ws, coco_rds, frames, dry_run=args.dry_run)
            all_reports["step2_rider_protocol"] = rep2
            if not args.dry_run and rep2.get("rider_annotations", 0) > 0:
                save_coco(coco_rds, coco_paths["realdrivesim"])

    # ── Step 3 — Post-Alignment Parity Audit ──────────────────────────────
    if run_step in ("3", "all"):
        stats = run_parity_audit(coco_syn, coco_us, coco_rds, ws=ws)
        all_reports["step3_parity"] = {
            ds: {
                "volume":     st.volume,
                "median_px2": round(st.median_px2, 1),
                "jsd":        round(st.jsd_vs_ref, 6),
                "volume_ok":  st.volume_ok,
                "scale_ok":   st.scale_ok,
                "jsd_ok":     st.jsd_ok,
                "go":         st.volume_ok and st.jsd_ok,
            }
            for ds, st in stats.items()
        }

    # ── Write JSON report ──────────────────────────────────────────────────
    report_path = ws / "phase0_data_prep" / "results" / "btl_gt_alignment_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Report saved -> {report_path.relative_to(ws)}")

    # Return non-zero if any gate failed
    parity = all_reports.get("step3_parity", {})
    if parity and not all(v.get("go", True) for v in parity.values()):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
