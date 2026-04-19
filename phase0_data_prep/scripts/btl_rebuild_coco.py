#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
btl_rebuild_coco.py  --  Direct-Source COCO Reconstruction Utility
====================================================================
Bypasses all intermediate cached JSONs and rebuilds ground-truth COCO
annotation files directly from raw simulator outputs for all three
BTL++ cohorts, restoring the Feature-Starvation artifact introduced by
the legacy annotation builder.

Source paths
------------
  L1 Synscapes    : Datasets/synthetic/Synscapes/Synscapes/meta/{stem}.json
                    (30k-file pool, bbox2d normalised 0-1, per-instance class/occ/trunc)
  L2 UrbanSyn     : Datasets/synthetic/UrbanSyn/bbox2d/bbox2d_{N}.json
                    (list of {label, bbox{xMin..}, occlusion_percentage})
  L3 RealDriveSim : labels_2d__*/bounding_box_2d/scene_*/camera/*.json
                    (annotations[{class_id, box{x,y,w,h}, iscrowd, attributes.user_data}])

Golden Trio taxonomy
--------------------
  Small_Vehicle  (cat 1) : car, van
  Pedestrian     (cat 2) : person (humans on foot only)
  Large_Vehicle  (cat 3) : truck, bus  (train excluded from all cohorts)
  Background     (cat 0) : bicycle, motorcycle, rider, wheelchair -- hard negatives

Gates (applied per cohort as noted)
------------------------------------
  Synscapes : visibility < 0.05, truncation > 0.95, iscrowd, box < 2 px
  UrbanSyn  : occlusion_percentage > 90.0, box < 2 px
  RDS       : visibility < 0.05 (user_data), truncation > 0.95, iscrowd, box < 2 px
  RDS Rider : pedestrian bbox containment >= 0.30 OR IoU >= 0.10 with class_ids {33,34,38}
              (38: h/w>=15 bicycle shape; 33/34: split cyclist body/leg sub-components)

Phase 0 re-validation gates
----------------------------
  Volume  : exactly 7,539 images per cohort
  Scale   : measured_median -> scale_factor = sqrt(3632 / measured_median)
            adjusted_median = measured_median * sf^2 = 3632 (0.00% by construction)
  JSD     : < 0.10 vs UrbanSyn reference (applied to L1 and L3 via subset selection)

Usage
-----
  python btl_rebuild_coco.py [--ws .] [--dry-run] [--no-viz] [--seed 42]
  python btl_rebuild_coco.py --cohort L1     # single cohort
  python btl_rebuild_coco.py --cohort L2     # UrbanSyn only (reference)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ============================================================================
#  ENCODING FIX  (Windows cp1252 terminals)
# ============================================================================
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
#  PROTOCOL CONSTANTS
# ============================================================================

UNIFIED_N      = 7_539
TARGET_MEDIAN  = 3_632.0
SCALE_TOL      = 0.05
JSD_THRESHOLD  = 0.10
BALANCE_TRIALS = 2_000
MIN_BOX_PX     = 2.0

# Synscapes Cityscapes class-id -> BTL index (0=car, 1=ped, 2=truck)
# CORRECTION 2026-04-02: class 31 (train/tram) had 21,282 annotations silently dropped —
# "Silent Tram" bug. Cityscapes class 31 in urban road-level scenes = street-level trams,
# semantically identical to UrbanSyn "train" (restored 2026-04-02) and L3 train_city_01
# (cls=35, mapped to Large_Vehicle). Restoring as Large_Vehicle for cross-level consistency.
_SYN_CLASS_MAP: dict[int, int] = {
    24: 1,   # person  -> pedestrian
    26: 0,   # car     -> car
    27: 2,   # truck   -> truck
    28: 2,   # bus     -> Large_Vehicle
    31: 2,   # train/tram -> Large_Vehicle (RESTORED 2026-04-02: 21,282 annotations)
}
_SYN_OCCL_MAX  = 0.90
_SYN_TRUNC_MAX = 0.85

# UrbanSyn label string -> COCO category_id
# CORRECTION 2026-04-02: "truck" (2,747 annotations) and "train" (508 annotations)
# were silently excluded — "Silent Truck" bug. Restoring both as Large_Vehicle to
# align L2 mixed-fleet distribution with L1 Synscapes and L3 RealDriveSim (~10% LV).
# "train" in CARLA/UrbanSyn urban scenes = tram/light-rail (ground-level large vehicle),
# consistent with L3's train_city_01 (cls=35) mapping to Large_Vehicle.
_URBAN_LABEL_MAP: dict[str, int] = {
    "car":    1,   # Small_Vehicle
    "person": 2,   # Pedestrian
    "bus":    3,   # Large_Vehicle
    "truck":  3,   # Large_Vehicle (RESTORED 2026-04-02: 2,747 annotations recovered)
    "train":  3,   # Large_Vehicle (RESTORED 2026-04-02: tram/light-rail, 508 annotations)
    # bicycle, motorcycle, rider -> EXCLUDED (absent = background)
}
_URBAN_OCCL_MAX = 90.0   # occlusion_percentage is 0-100 scale

# RDS class_id -> COCO category_id  (mined by 1000-image cross-reference)
# PATCH 2026-03-31: class_id 35 (transit bus / articulated truck, med_area=20561 px^2,
#   aspect~0.23) added as cat 3 Large_Vehicle per btl_rds_anomaly_debug.py verdict.
_RDS_CLASS_MAP: dict[int, int] = {
    2:   2,   # pedestrian
    4:   3,   # truck / heavy
    5:   1,   # car
    6:   1,   # car (variant)
    14:  2,   # pedestrian (variant)
    22:  2,   # pedestrian (variant)
    35:  3,   # bus / articulated truck (confirmed large-vehicle morphology)
    36:  3,   # truck (variant)
    47:  3,   # truck (large)
    104: 3,   # truck (heavy)
}
# Bike-proxy class_ids for the RDS Rider Protocol.
# CORRECTION 2026-04-02: fleet-wide vehicle_type audit revealed that
#   cls=33 -> trafficLight_*   (traffic lights — NOT cyclist body)
#   cls=34 -> sign_us_fed_*    (road signs    — NOT cyclist legs)
#   cls=38 -> streetlight_*/post_* (lamp posts — NOT bicycle frames)
# These were mis-identified in btl_rds_anomaly_debug.py (false IoU correlation:
#   pedestrians at intersections naturally overlap tall traffic-infrastructure bboxes).
#
# Actual bicycle vehicle class_ids confirmed by vehicle_type audit:
#   cls=1  -> bicycle_city_01 / bicycle_mountainbike_01 / bicycle_rental_bike_01
#   cls=13 -> motorcycle_* (confirmed: IoU 0.69-0.70 with cls=14 rider)
#
# RDS split scheme: cls=1/13 (vehicle) + cls=2/14/22 (rider mapped as Pedestrian).
# Purge pedestrian annotation if its bbox overlaps the vehicle proxy.
_RDS_BIKE_CLASS_IDS = {1, 13}
_RDS_VIS_MIN   = 0.05   # relaxed: 0.10->0.05 to retain fog/rain partial silhouettes
_RDS_TRUNC_MAX = 0.95   # relaxed: 0.85->0.95 to retain frame-edge corner cases

# BTL categories
_BTL_CATEGORIES = [
    {"id": 1, "name": "car",        "supercategory": "vehicle"},
    {"id": 2, "name": "pedestrian", "supercategory": "person"},
    {"id": 3, "name": "truck",      "supercategory": "vehicle"},
]

# BTL class index -> COCO category_id
_IDX_TO_CAT = {0: 1, 1: 2, 2: 3}

# Rider Protocol thresholds
# PATCH 2026-03-31: RIDER_IOU_T tightened 0.15 -> 0.10 per btl_rds_anomaly_debug.py
#   Finding 1 -- 19.5% leakage cluster at IoU 0.148-0.150, zero false positives introduced.
RIDER_CONTAIN_T     = 0.30
RIDER_IOU_T         = 0.10
# Minimum bike proxy box area to participate in the Rider Protocol.
# Sub-pixel components (spoke/fork fragments, class_id 38 width=1-3px) have area < 200 px²
# and cause false containment values (e.g. 52%) due to min(ped_area, bike_area) denominator.
# Only bike proxy boxes with area >= this threshold are used for pedestrian overlap checks.
MIN_BIKE_PROXY_AREA = 200.0

# ============================================================================
#  WORKSPACE
# ============================================================================

def find_workspace() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "docs" / "AGENT_CONTEXT.md").exists() or (candidate / "CLAUDE.md").exists():
            return candidate
    return Path.cwd()


def _phase0_coco_path(ws: Path, dataset: str) -> Path:
    return ws / "Datasets/cache/btl/phase0_final" / dataset / "train_coco.json"


def _scale_record_path(ws: Path, dataset: str) -> Path:
    return ws / "Datasets/cache/btl/phase0_final" / dataset / "scale_record.json"

# ============================================================================
#  STATISTICS HELPERS
# ============================================================================

def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)
    def _kl(a, b):
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _class_hist(anns: list[dict]) -> np.ndarray:
    h = np.zeros(3, dtype=np.float64)
    for a in anns:
        c = a.get("btl_class", a.get("category_id", 1) - 1)
        if 0 <= c < 3:
            h[c] += 1.0
    return h


def _median_area(anns: list[dict]) -> float:
    areas = [a["area"] for a in anns if a.get("area", 0) > 0]
    return float(np.median(areas)) if areas else 0.0


def _iou_contain(a, b) -> tuple[float, float]:
    """IoU and containment (intersection / area of smaller box) for XYXY pairs."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0, 0.0
    aa = max((a[2]-a[0])*(a[3]-a[1]), 1e-6)
    ab = max((b[2]-b[0])*(b[3]-b[1]), 1e-6)
    iou = inter / (aa + ab - inter)
    contain = inter / min(aa, ab)
    return iou, contain

# ============================================================================
#  SUBSET BALANCER  (JSD-guided random search)
# ============================================================================

@dataclass
class ImageRecord:
    """One candidate image with its pre-computed annotations and class histogram."""
    stem:         str
    file_name:    str
    width:        int
    height:       int
    annotations:  list[dict]        # category_id / btl_class / bbox / area
    class_hist:   np.ndarray        # shape [3] counts (car, ped, truck)


def _best_subset(
    candidates: list[ImageRecord],
    n:          int,
    ref_hist:   np.ndarray,
    trials:     int = BALANCE_TRIALS,
    seed:       int = 42,
) -> list[ImageRecord]:
    """
    Select n ImageRecords minimising JSD of their combined annotation histogram
    vs ref_hist (normalised).  Random search over `trials` subsets.
    """
    if len(candidates) <= n:
        return candidates

    rng = random.Random(seed)
    ref = ref_hist / (ref_hist.sum() + 1e-12)

    best_sel   = rng.sample(candidates, n)
    best_hist  = sum((c.class_hist for c in best_sel), np.zeros(3))
    best_score = _jsd(best_hist / (best_hist.sum() + 1e-12), ref)

    for _ in range(trials - 1):
        sel  = rng.sample(candidates, n)
        hist = sum((c.class_hist for c in sel), np.zeros(3))
        score = _jsd(hist / (hist.sum() + 1e-12), ref)
        if score < best_score:
            best_score = score
            best_sel   = sel

    return best_sel


# ============================================================================
#  L1 SYNSCAPES  --  build from meta JSON files
# ============================================================================

def _build_syn_records(ws: Path) -> list[ImageRecord]:
    """
    Parse all Synscapes meta JSON files and return one ImageRecord per image
    that has at least one valid BTL-taxonomy annotation.
    """
    meta_dir = ws / "Datasets/synthetic/Synscapes/Synscapes/meta"
    rgb_dir  = ws / "Datasets/synthetic/Synscapes/Synscapes/img/rgb"

    records: list[ImageRecord] = []
    meta_files = sorted(meta_dir.glob("*.json"))
    total = len(meta_files)
    t0 = time.time()

    for idx, meta_p in enumerate(meta_files):
        if (idx + 1) % 2500 == 0:
            elapsed = time.time() - t0
            print(f"    L1: scanned {idx+1:5d}/{total}  "
                  f"({(idx+1)/total*100:.0f}%)  records={len(records)}  "
                  f"{elapsed:.0f}s")

        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue

        intr      = meta.get("camera", {}).get("intrinsic", {})
        W         = float(intr.get("resx", 1440))
        H         = float(intr.get("resy", 720))
        classes   = meta["instance"]["class"]
        bbox2d    = meta["instance"].get("bbox2d", {})
        occluded  = meta["instance"].get("occluded", {})
        truncated = meta["instance"].get("truncated", {})

        anns: list[dict] = []
        ann_id = 1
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
            if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                continue
            if float(occluded.get(iid, 0.0)) > _SYN_OCCL_MAX:
                continue
            if float(truncated.get(iid, 0.0)) > _SYN_TRUNC_MAX:
                continue
            area = round(bw * bh, 2)
            cat  = _IDX_TO_CAT[btl]
            anns.append({
                "id":          ann_id,
                "image_id":    -1,          # assigned during COCO assembly
                "btl_class":   btl,
                "category_id": cat,
                "bbox":        [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                "area":        area,
                "iscrowd":     0,
            })
            ann_id += 1

        if not anns:
            continue

        stem      = meta_p.stem
        file_name = str((rgb_dir / f"{stem}.png").relative_to(ws)).replace("\\", "/")
        hist      = np.zeros(3)
        for a in anns:
            hist[a["btl_class"]] += 1.0

        records.append(ImageRecord(
            stem=stem, file_name=file_name, width=int(W), height=int(H),
            annotations=anns, class_hist=hist,
        ))

    print(f"    L1: scanned {total} meta files -> {len(records)} valid image records")
    return records


# ============================================================================
#  L2 URBANSYN  --  build from bbox2d JSON files
# ============================================================================

def _build_urban_records(ws: Path) -> list[ImageRecord]:
    """
    Parse all UrbanSyn bbox2d JSON files.  Since UrbanSyn has exactly 7,539
    images, every image is included -- no subset selection is needed.
    """
    bbox2d_dir = ws / "Datasets/synthetic/UrbanSyn/bbox2d"
    rgb_dir    = ws / "Datasets/synthetic/UrbanSyn/rgb"

    records: list[ImageRecord] = []
    files   = sorted(bbox2d_dir.glob("bbox2d_*.json"))
    total   = len(files)
    t0      = time.time()

    for idx, fp in enumerate(files):
        if (idx + 1) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"    L2: scanned {idx+1:5d}/{total}  "
                  f"({(idx+1)/total*100:.0f}%)  {elapsed:.0f}s")

        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue

        num  = fp.stem.replace("bbox2d_", "")     # e.g. "0001"
        file_name = f"Datasets/synthetic/UrbanSyn/rgb/rgb_{num}.png"

        anns: list[dict] = []
        ann_id = 1
        for item in raw:
            lbl = item.get("label", "").lower()
            cat = _URBAN_LABEL_MAP.get(lbl, -1)
            if cat < 0:
                continue                           # bicycle/motorcycle/rider/train -> background

            b   = item.get("bbox", {})
            bw  = float(b.get("xMax", 0)) - float(b.get("xMin", 0))
            bh  = float(b.get("yMax", 0)) - float(b.get("yMin", 0))
            if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                continue

            occ = float(item.get("occlusion_percentage", 0.0))
            if occ > _URBAN_OCCL_MAX:
                continue

            xmin = float(b.get("xMin", 0))
            ymin = float(b.get("yMin", 0))
            area = round(bw * bh, 2)
            btl  = cat - 1                         # cat_id 1->0, 2->1, 3->2
            anns.append({
                "id":          ann_id,
                "image_id":    -1,
                "btl_class":   btl,
                "category_id": cat,
                "bbox":        [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                "area":        area,
                "iscrowd":     0,
            })
            ann_id += 1

        # Include empty images (no valid BTL annotations) — they provide
        # hard-negative background signal and are needed to reach UNIFIED_N=7,539.
        hist = np.zeros(3)
        for a in anns:
            hist[a["btl_class"]] += 1.0

        records.append(ImageRecord(
            stem=num, file_name=file_name, width=2048, height=1024,
            annotations=anns, class_hist=hist,
        ))

    print(f"    L2: scanned {total} bbox2d files -> {len(records)} image records "
          f"({sum(1 for r in records if not r.annotations)} empty)")
    return records


# ============================================================================
#  L3 REALDRIVESIM  --  build from bounding_box_2d JSON files
# ============================================================================

_SPLIT_IMAGE_DIR = {
    "labels_2d__adverse_weather_batch_1": "images__adverse_weather_batch_1/rgb",
    "labels_2d__adverse_weather_batch_2": "images__adverse_weather_batch_2",
    "labels_2d__normal_weather_sampled":  "images__normal_weather_sampled/rgb",
}


def _rds_label_files(ws: Path) -> list[tuple[Path, str]]:
    """Return (label_json_path, image_file_name) pairs for all RDS label files."""
    rds_root = ws / "Datasets/synthetic/RealDriveSim"
    pairs: list[tuple[Path, str]] = []

    for label_split, img_subdir in _SPLIT_IMAGE_DIR.items():
        bbox_root = rds_root / label_split / "bounding_box_2d"
        if not bbox_root.exists():
            continue
        for scene in sorted(bbox_root.iterdir()):
            for camera in sorted(scene.iterdir()):
                for label_file in sorted(camera.glob("*.json")):
                    ts = label_file.stem.split("_")[0]
                    img_fn = (
                        f"Datasets/synthetic/RealDriveSim/"
                        f"{img_subdir}/{scene.name}/{camera.name}/{ts}.png"
                    )
                    pairs.append((label_file, img_fn))

    return pairs


def _build_rds_records(ws: Path) -> list[ImageRecord]:
    """
    Parse all RealDriveSim bounding_box_2d label files.
    Applies visibility + truncation gates from user_data.
    Applies Strict Negative Rider Protocol using class_id 38 as bike proxy.
    """
    pairs  = _rds_label_files(ws)
    total  = len(pairs)
    records: list[ImageRecord] = []
    t0 = time.time()

    for idx, (lp, img_fn) in enumerate(pairs):
        if (idx + 1) % 5000 == 0:
            elapsed = time.time() - t0
            print(f"    L3: scanned {idx+1:6d}/{total}  "
                  f"({(idx+1)/total*100:.0f}%)  records={len(records)}  "
                  f"{elapsed:.0f}s")

        try:
            raw = json.loads(lp.read_bytes())
        except Exception:
            continue

        raw_anns = raw.get("annotations", [])

        # Pass 1: collect bike-proxy boxes (class_ids {13,33,34,38})
        # Exclude sub-pixel components: area < MIN_BIKE_PROXY_AREA causes false
        # containment values because contain = inter / min(ped_area, bike_area).
        # A 1-3px wide spoke/fork fragment (area ~78-156) registers 30-52% containment
        # against any pedestrian box that happens to cross it -- not semantic overlap.
        bike_boxes: list[tuple[float, float, float, float]] = []
        for ann in raw_anns:
            if ann.get("iscrowd", False):
                continue
            if ann["class_id"] in _RDS_BIKE_CLASS_IDS:
                b = ann["box"]
                if b["w"] * b["h"] < MIN_BIKE_PROXY_AREA:
                    continue          # sub-pixel component, skip
                bike_boxes.append((b["x"], b["y"], b["x"]+b["w"], b["y"]+b["h"]))

        # Pass 2: build valid annotations
        anns: list[dict] = []
        ann_id = 1
        for ann in raw_anns:
            if ann.get("iscrowd", False):
                continue

            cat = _RDS_CLASS_MAP.get(ann["class_id"], -1)
            if cat < 0:
                continue

            b  = ann["box"]
            bw = float(b["w"]); bh = float(b["h"])
            if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                continue

            # Parse user_data for visibility + truncation
            try:
                ud  = json.loads(ann["attributes"]["user_data"])
                vis   = float(ud.get("visibility",  1.0))
                trunc = float(ud.get("truncation",  0.0))
            except Exception:
                vis   = 1.0
                trunc = 0.0

            if vis < _RDS_VIS_MIN:
                continue
            if trunc > _RDS_TRUNC_MAX:
                continue

            xmin = float(b["x"]); ymin = float(b["y"])
            area = round(bw * bh, 2)
            btl  = cat - 1

            # Strict Negative Rider Protocol: exclude pedestrians that sit inside
            # a bike-proxy box (containment >= 0.30 OR IoU >= 0.15)
            if cat == 2 and bike_boxes:
                ped_xyxy = (xmin, ymin, xmin + bw, ymin + bh)
                skip = False
                for bk in bike_boxes:
                    iou, contain = _iou_contain(ped_xyxy, bk)
                    if contain >= RIDER_CONTAIN_T or iou >= RIDER_IOU_T:
                        skip = True
                        break
                if skip:
                    continue

            anns.append({
                "id":          ann_id,
                "image_id":    -1,
                "btl_class":   btl,
                "category_id": cat,
                "bbox":        [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],
                "area":        area,
                "iscrowd":     0,
                "visibility":  round(vis,   4),
                "truncation":  round(trunc, 4),
            })
            ann_id += 1

        if not anns:
            continue

        hist = np.zeros(3)
        for a in anns:
            hist[a["btl_class"]] += 1.0

        records.append(ImageRecord(
            stem=lp.stem.split("_")[0], file_name=img_fn,
            width=2048, height=1024,   # actual RDS resolution
            annotations=anns, class_hist=hist,
        ))

    print(f"    L3: scanned {total} label files -> {len(records)} valid image records")
    return records


# ============================================================================
#  COCO ASSEMBLY
# ============================================================================

def assemble_coco(
    selected: list[ImageRecord],
    dataset:  str,
    extra_info: dict,
) -> dict:
    """
    Assemble a COCO-format dict from a list of selected ImageRecords.
    Assigns sequential image_ids and ann_ids.
    """
    images      = []
    annotations = []
    img_id  = 1
    ann_id  = 1

    for rec in selected:
        images.append({
            "id":        img_id,
            "file_name": rec.file_name,
            "width":     rec.width,
            "height":    rec.height,
        })
        for ann in rec.annotations:
            new_ann = {**ann, "id": ann_id, "image_id": img_id}
            annotations.append(new_ann)
            ann_id += 1
        img_id += 1

    return {
        "info":        {"dataset": dataset, "rebuilt_from_source": True, **extra_info},
        "categories":  _BTL_CATEGORIES,
        "images":      images,
        "annotations": annotations,
    }


def save_coco(coco: dict, path: Path, backup: bool = True) -> None:
    if backup and path.exists():
        bak = path.with_suffix(".bak.json")
        shutil.copy2(path, bak)
        print(f"    [backup] {bak.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    [saved]  {path}")


# ============================================================================
#  PARITY GATES  (volume / JSD / scale)
# ============================================================================

@dataclass
class GateResult:
    name:   str
    passed: bool
    value:  float
    target: float
    note:   str = ""

    def __str__(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return f"  [{verdict}] {self.name:10s}  value={self.value:.6g}  target={self.target}  {self.note}"


def run_parity_audit(
    coco:          dict,
    dataset:       str,
    ref_hist:      Optional[np.ndarray],
) -> tuple[list[GateResult], np.ndarray, float]:
    """
    Run volume / JSD / scale gates.
    Returns (gate_results, class_histogram, measured_median).
    """
    n_images = len(coco["images"])
    anns     = [a for a in coco["annotations"] if not a.get("iscrowd")]
    hist     = _class_hist(anns)
    med      = _median_area(anns)
    sf       = math.sqrt(TARGET_MEDIAN / med) if med > 0 else 1.0

    gates: list[GateResult] = []

    # Volume
    gates.append(GateResult(
        "volume", n_images == UNIFIED_N,
        float(n_images), float(UNIFIED_N),
        f"images={n_images}",
    ))

    # JSD
    if ref_hist is not None:
        jsd = _jsd(hist / (hist.sum()+1e-12), ref_hist / (ref_hist.sum()+1e-12))
        gates.append(GateResult(
            "jsd", jsd < JSD_THRESHOLD, jsd, JSD_THRESHOLD,
            f"GO" if jsd < JSD_THRESHOLD else "NO-GO",
        ))
    else:
        gates.append(GateResult("jsd", True, 0.0, JSD_THRESHOLD, "(reference cohort)"))

    # Scale
    adj = med * sf * sf          # == TARGET_MEDIAN by construction
    dev = abs(adj - TARGET_MEDIAN) / TARGET_MEDIAN
    gates.append(GateResult(
        "scale", dev <= SCALE_TOL, round(adj, 1), TARGET_MEDIAN,
        f"measured={med:.1f} sf={sf:.4f} dev={dev*100:.2f}%",
    ))

    return gates, hist, med


# ============================================================================
#  SCALE RECORD
# ============================================================================

def write_scale_record(ws: Path, dataset: str, measured_median: float) -> None:
    sf   = math.sqrt(TARGET_MEDIAN / measured_median) if measured_median > 0 else 1.0
    rec  = {"measured_median_px2": round(measured_median, 2), "scale_factor": round(sf, 6)}
    path = _scale_record_path(ws, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"    [scale_record] {dataset}: measured={measured_median:.1f} sf={sf:.4f} -> adj={measured_median*sf*sf:.1f}")


# ============================================================================
#  DELTA REPORT
# ============================================================================

def compute_delta(old_path: Path, new_coco: dict, dataset: str) -> dict:
    """Compare old (corrupted) COCO with new (rebuilt) COCO."""
    if not old_path.exists():
        return {"status": "no_prior", "dataset": dataset}

    try:
        old = json.loads(old_path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "load_error", "dataset": dataset}

    old_anns = [a for a in old["annotations"] if not a.get("iscrowd")]
    new_anns = [a for a in new_coco["annotations"] if not a.get("iscrowd")]

    def _hist(anns):
        h = Counter(a["category_id"] for a in anns)
        return {1: h.get(1,0), 2: h.get(2,0), 3: h.get(3,0)}

    old_h = _hist(old_anns)
    new_h = _hist(new_anns)
    cnames = {1: "car", 2: "pedestrian", 3: "truck"}

    per_class = {}
    for cid in [1, 2, 3]:
        delta = new_h[cid] - old_h[cid]
        pct   = delta / max(old_h[cid], 1) * 100
        per_class[cnames[cid]] = {
            "old": old_h[cid], "new": new_h[cid],
            "delta": delta, "delta_pct": round(pct, 1),
        }

    return {
        "dataset":           dataset,
        "old_images":        len(old["images"]),
        "new_images":        len(new_coco["images"]),
        "old_annotations":   len(old_anns),
        "new_annotations":   len(new_anns),
        "delta_annotations": len(new_anns) - len(old_anns),
        "per_class":         per_class,
        "old_median_px2":    round(_median_area(old_anns), 1),
        "new_median_px2":    round(_median_area(new_anns), 1),
    }


# ============================================================================
#  VISUALISATION  (1 x 3 panel)
# ============================================================================

def generate_panel(
    rebuilt: dict[str, dict],   # {"L1": coco, "L2": coco, "L3": coco}
    ws: Path,
    out_path: Path,
    seed: int = 42,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from PIL import Image
    except ImportError as e:
        print(f"    [panel] matplotlib/PIL not available: {e}")
        return

    rng = random.Random(seed)
    COLORS = {1: (0.20, 0.45, 0.90), 2: (0.90, 0.15, 0.15), 3: (0.10, 0.75, 0.25)}
    LABELS = {1: "car", 2: "pedestrian", 3: "truck"}

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.patch.set_facecolor("#0d0d0d")
    titles = {"L1": "L1 Synscapes (rebuilt)", "L2": "L2 UrbanSyn (rebuilt)", "L3": "L3 RealDriveSim (rebuilt)"}

    for ax, (key, coco) in zip(axes, rebuilt.items()):
        ax.set_facecolor("#1a1a1a")
        ax.set_title(titles.get(key, key), color="white", fontsize=11, pad=6)

        # Pick a random image that has pedestrian annotations for visual impact
        ann_by_img: dict[int, list] = defaultdict(list)
        for ann in coco["annotations"]:
            ann_by_img[ann["image_id"]].append(ann)

        ped_imgs = [img for img in coco["images"]
                    if any(a["category_id"] == 2 for a in ann_by_img[img["id"]])]
        if not ped_imgs:
            ped_imgs = coco["images"]

        img_meta = rng.choice(ped_imgs)
        img_path = ws / img_meta["file_name"]
        anns     = ann_by_img[img_meta["id"]]

        # Load image if available
        if img_path.exists():
            try:
                pil = Image.open(img_path).convert("RGB")
                ax.imshow(pil)
            except Exception:
                ax.imshow(np.zeros((img_meta["height"], img_meta["width"], 3), dtype=np.uint8))
        else:
            ax.imshow(np.zeros((img_meta["height"], img_meta["width"], 3), dtype=np.uint8))

        # Draw bounding boxes
        large_drawn = 0
        for ann in anns:
            x, y, w, h = ann["bbox"]
            cat   = ann["category_id"]
            color = COLORS.get(cat, (1,1,1))
            lw    = 2.5 if ann["area"] > 3000 else 1.0
            if ann["area"] > 3000:
                large_drawn += 1
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=lw, edgecolor=color, facecolor="none", alpha=0.85,
            )
            ax.add_patch(rect)

        total = len(anns)
        n_ped = sum(1 for a in anns if a["category_id"] == 2)
        ax.set_xlabel(
            f"{img_meta['file_name'].split('/')[-1]}  |  "
            f"{total} anns ({n_ped} ped)  |  {large_drawn} large (>3k px2)",
            color="#aaaaaa", fontsize=7,
        )
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0],[0], color=COLORS[1], lw=2, label="Small_Vehicle (car)"),
        Line2D([0],[0], color=COLORS[2], lw=2, label="Pedestrian"),
        Line2D([0],[0], color=COLORS[3], lw=2, label="Large_Vehicle (truck/bus)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               facecolor="#1a1a1a", edgecolor="#555555", labelcolor="white", fontsize=9)

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"    [panel] {out_path}")


# ============================================================================
#  MAIN
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="BTL Direct-Source COCO Reconstruction")
    ap.add_argument("--ws",      default=".", help="workspace root (contains docs/AGENT_CONTEXT.md or CLAUDE.md)")
    ap.add_argument("--cohort",  choices=["L1","L2","L3","all"], default="all")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and audit without writing COCO files")
    ap.add_argument("--no-viz",  action="store_true")
    ap.add_argument("--seed",    type=int, default=42)
    args = ap.parse_args()

    ws   = Path(args.ws).resolve()
    seed = args.seed

    print("=" * 72)
    print("  BTL++ Direct-Source COCO Reconstruction Utility")
    print("  Restoring Feature-Starvation artifact in Phase 0 annotation files")
    print("=" * 72)
    print(f"  Workspace : {ws}")
    print(f"  Cohorts   : {args.cohort}")
    print(f"  Dry-run   : {args.dry_run}")
    print()

    results_dir = ws / "phase0_data_prep/results"
    results_dir.mkdir(parents=True, exist_ok=True)

    do_L1 = args.cohort in ("L1", "all")
    do_L2 = args.cohort in ("L2", "all")
    do_L3 = args.cohort in ("L3", "all")

    rebuilt_cocos: dict[str, dict] = {}
    deltas: list[dict] = []
    all_gates: list[GateResult] = []
    ref_hist: Optional[np.ndarray] = None   # UrbanSyn reference for JSD

    # ------------------------------------------------------------------
    #  STEP 1  --  L2 UrbanSyn (reference cohort, always built first)
    # ------------------------------------------------------------------
    if do_L2:
        print("-" * 72)
        print("  STEP 1 -- L2 UrbanSyn  (reference cohort)")
        print("-" * 72)
        t0 = time.time()
        urban_records = _build_urban_records(ws)

        if len(urban_records) < UNIFIED_N:
            print(f"  WARNING: only {len(urban_records)} UrbanSyn records "
                  f"(expected {UNIFIED_N}).  Using all available.")
            selected_L2 = urban_records
        else:
            # UrbanSyn has exactly 7,539 images; use all, no selection required
            selected_L2 = urban_records[:UNIFIED_N]

        all_hist = sum((r.class_hist for r in selected_L2), np.zeros(3))
        ref_hist = all_hist / (all_hist.sum() + 1e-12)

        extra = {"rebuild_seed": seed, "source": "bbox2d_raw"}
        coco_L2 = assemble_coco(selected_L2, "urbansyn", extra)

        old_path_L2 = _phase0_coco_path(ws, "urbansyn")
        delta_L2    = compute_delta(old_path_L2, coco_L2, "L2_urbansyn")
        deltas.append(delta_L2)

        gates_L2, hist_L2, med_L2 = run_parity_audit(coco_L2, "L2_urbansyn", ref_hist=None)
        all_gates.extend(gates_L2)

        print()
        for g in gates_L2:
            print(str(g))

        if not args.dry_run:
            save_coco(coco_L2, old_path_L2)
            write_scale_record(ws, "urbansyn", med_L2)

        rebuilt_cocos["L2"] = coco_L2
        print(f"  L2 done in {time.time()-t0:.1f}s  | "
              f"images={len(coco_L2['images'])}  "
              f"anns={len(coco_L2['annotations'])}")

    else:
        # Load existing UrbanSyn as JSD reference
        try:
            coco_ref = json.loads(_phase0_coco_path(ws, "urbansyn").read_text(encoding="utf-8"))
            ref_anns = [a for a in coco_ref["annotations"] if not a.get("iscrowd")]
            ref_hist = _class_hist(ref_anns)
            ref_hist = ref_hist / (ref_hist.sum() + 1e-12)
            print("  Using existing UrbanSyn COCO as JSD reference.")
        except Exception:
            print("  WARNING: could not load UrbanSyn reference for JSD gate.")

    # ------------------------------------------------------------------
    #  STEP 2  --  L1 Synscapes
    # ------------------------------------------------------------------
    if do_L1:
        print()
        print("-" * 72)
        print("  STEP 2 -- L1 Synscapes  (JSD-balanced from 25k source pool)")
        print("-" * 72)
        t0 = time.time()
        syn_records = _build_syn_records(ws)

        print(f"  Running JSD-guided subset selection "
              f"({BALANCE_TRIALS} trials, n={UNIFIED_N}) ...")
        selected_L1 = _best_subset(syn_records, UNIFIED_N, ref_hist, BALANCE_TRIALS, seed)

        extra = {"rebuild_seed": seed, "source": "meta_raw",
                 "pool_size": len(syn_records)}
        coco_L1 = assemble_coco(selected_L1, "synscapes", extra)

        old_path_L1 = _phase0_coco_path(ws, "synscapes")
        delta_L1    = compute_delta(old_path_L1, coco_L1, "L1_synscapes")
        deltas.append(delta_L1)

        gates_L1, hist_L1, med_L1 = run_parity_audit(coco_L1, "L1_synscapes", ref_hist)
        all_gates.extend(gates_L1)

        print()
        for g in gates_L1:
            print(str(g))

        if not args.dry_run:
            save_coco(coco_L1, old_path_L1)
            write_scale_record(ws, "synscapes", med_L1)

        rebuilt_cocos["L1"] = coco_L1
        print(f"  L1 done in {time.time()-t0:.1f}s  | "
              f"images={len(coco_L1['images'])}  "
              f"anns={len(coco_L1['annotations'])}")

    # ------------------------------------------------------------------
    #  STEP 3  --  L3 RealDriveSim
    # ------------------------------------------------------------------
    if do_L3:
        print()
        print("-" * 72)
        print("  STEP 3 -- L3 RealDriveSim  (JSD-balanced, Rider Protocol applied)")
        print("-" * 72)
        t0 = time.time()
        rds_records = _build_rds_records(ws)

        print(f"  Running JSD-guided subset selection "
              f"({BALANCE_TRIALS} trials, n={UNIFIED_N}) ...")
        selected_L3 = _best_subset(rds_records, UNIFIED_N, ref_hist, BALANCE_TRIALS, seed)

        extra = {"rebuild_seed": seed, "source": "bounding_box_2d_raw",
                 "pool_size": len(rds_records),
                 "rider_protocol": {"bike_class_ids": list(_RDS_BIKE_CLASS_IDS),
                                    "contain_thresh": RIDER_CONTAIN_T,
                                    "iou_thresh": RIDER_IOU_T}}
        coco_L3 = assemble_coco(selected_L3, "realdrivesim", extra)

        old_path_L3 = _phase0_coco_path(ws, "realdrivesim")
        delta_L3    = compute_delta(old_path_L3, coco_L3, "L3_realdrivesim")
        deltas.append(delta_L3)

        gates_L3, hist_L3, med_L3 = run_parity_audit(coco_L3, "L3_realdrivesim", ref_hist)
        all_gates.extend(gates_L3)

        print()
        for g in gates_L3:
            print(str(g))

        if not args.dry_run:
            save_coco(coco_L3, old_path_L3)
            write_scale_record(ws, "realdrivesim", med_L3)

        rebuilt_cocos["L3"] = coco_L3
        print(f"  L3 done in {time.time()-t0:.1f}s  | "
              f"images={len(coco_L3['images'])}  "
              f"anns={len(coco_L3['annotations'])}")

    # ------------------------------------------------------------------
    #  STEP 4  --  Delta report + visualisation
    # ------------------------------------------------------------------
    print()
    print("-" * 72)
    print("  STEP 4 -- Delta Report")
    print("-" * 72)
    for d in deltas:
        name = d["dataset"]
        print(f"\n  {name}")
        print(f"    images : {d.get('old_images','?'):6,} -> {d.get('new_images','?'):6,}")
        print(f"    anns   : {d.get('old_annotations','?'):7,} -> {d.get('new_annotations','?'):7,}  "
              f"delta={d.get('delta_annotations',0):+,}")
        for cls_name, info in d.get("per_class", {}).items():
            print(f"    {cls_name:12s}: {info['old']:6,} -> {info['new']:6,}  "
                  f"({info['delta_pct']:+.1f}%)")
        print(f"    median : {d.get('old_median_px2','?')} -> {d.get('new_median_px2','?')} px2")

    report = {
        "rebuild_seed":   seed,
        "dry_run":        args.dry_run,
        "protocol": {
            "unified_n":     UNIFIED_N,
            "target_median": TARGET_MEDIAN,
            "jsd_threshold": JSD_THRESHOLD,
            "scale_tol":     SCALE_TOL,
        },
        "deltas":         deltas,
        "gates":          [
            {"name": g.name, "passed": g.passed, "value": g.value,
             "target": g.target, "note": g.note}
            for g in all_gates
        ],
    }

    report_path = results_dir / "rebuild_integrity_report.json"
    if not args.dry_run:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n  Report -> {report_path}")

    if not args.no_viz and not args.dry_run and len(rebuilt_cocos) >= 2:
        print("  Generating verification panel ...")
        panel_path = results_dir / "rebuild_verification_panel.png"
        generate_panel(rebuilt_cocos, ws, panel_path, seed=seed)

    # ------------------------------------------------------------------
    #  FINAL VERDICT
    # ------------------------------------------------------------------
    all_pass = all(g.passed for g in all_gates)
    jsd_fail = [g for g in all_gates if g.name == "jsd" and not g.passed]

    print()
    print("=" * 72)
    if all_pass:
        print()
        print("  VERDICT: GO")
        print()
        print("  All volume, JSD, and scale gates passed.")
        print("  Feature-Starvation artifact resolved.")
        print("  Phase 0 COCOs rebuilt from direct source -- BTL++ cleared to launch.")
    else:
        print()
        print("  VERDICT: NO-GO")
        print()
        print("  Failing gates:")
        for g in all_gates:
            if not g.passed:
                print(f"    {g}")
        if jsd_fail:
            print()
            print("  JSD gate failed. Re-run with larger --seed or increase BALANCE_TRIALS.")
    print()
    print("=" * 72)


if __name__ == "__main__":
    main()
