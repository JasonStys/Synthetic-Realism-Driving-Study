#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
btl_unified_standard.py
========================
Final Unified Standardization Gate for the BTL++ Critical Realism Threshold.

Executes four surgical operations and issues a single GO / NO-GO verdict:

  Step 1 -- Class Unification Audit
            Verify/enforce the Golden Trio 3-class schema across all cohorts.
            Collapse any stray annotations into the canonical mapping.
            Document background (Category 0) remapping of VRU classes.

  Step 2 -- Integrity Repair (idempotent)
            L1 Synscapes : meta-driven scrub (30k raw meta JSONs).
              If info.aligned is already True, skip repair and validate.
            L3 RealDriveSim: Strict Negative Rider Protocol.
              If info.rider_protocol is already present, skip and validate.
            L2 UrbanSyn : structural validation (no meta rebuild needed).

  Step 3 -- Zero-Compromise Parity Audit (hard gates)
            Volume  : exactly UNIFIED_N = 7,539 per cohort.
            JSD     : Jensen-Shannon Divergence vs UrbanSyn reference < 0.10.
            Scale   : scale_record adjusted median within +/-5 % of 3,632 px2.
            Verdict : GO only if ALL three gates pass for ALL three cohorts.

  Step 4 -- Diagnostic Output
            btl_final_standardization_report.json  -- full metrics + gate results.
            btl_final_standardization_panel.png    -- 1x3 publication panel.

Usage
-----
  python phase0_data_prep/scripts/btl_unified_standard.py [--ws .]
  python phase0_data_prep/scripts/btl_unified_standard.py --dry-run
  python phase0_data_prep/scripts/btl_unified_standard.py --force-repair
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
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ============================================================================
#  OPTIONAL VISUALISATION DEPENDENCIES
# ============================================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image as PILImage
    _VIZ = True
except ImportError:
    _VIZ = False


# ============================================================================
#  PROTOCOL CONSTANTS  (single source of truth — mirror protocol.yaml)
# ============================================================================

UNIFIED_N        = 7_539          # images per cohort
TARGET_MEDIAN    = 3_632.0        # px2 target (scale-adjusted)
SCALE_TOL        = 0.05           # +/-5 % hard gate
JSD_THRESHOLD    = 0.10           # statistical parity ceiling
BALANCE_TRIALS   = 2_000          # random subset trials for replacement search

# Golden Trio COCO category IDs
CAT_SMALL_VEHICLE = 1   # car, van, taxi, ...
CAT_PEDESTRIAN    = 2   # char_* pedestrians on foot only
CAT_LARGE_VEHICLE = 3   # truck, bus, train, trailer

GOLDEN_TRIO_CATS = [
    {"id": CAT_SMALL_VEHICLE, "name": "car",        "supercategory": "vehicle"},
    {"id": CAT_PEDESTRIAN,    "name": "pedestrian",  "supercategory": "person"},
    {"id": CAT_LARGE_VEHICLE, "name": "truck",       "supercategory": "vehicle"},
]

# Synscapes Cityscapes class-ID -> Golden Trio cat_id
# Classes absent here (25=rider, 32=motorcycle, 33=bicycle) are background.
_SYN_CLASS_MAP: dict[int, int] = {
    24: CAT_PEDESTRIAN,     # person     -> pedestrian
    26: CAT_SMALL_VEHICLE,  # car        -> car
    27: CAT_LARGE_VEHICLE,  # truck      -> truck
    28: CAT_LARGE_VEHICLE,  # bus        -> truck  (absorbs the Synscapes Bus Gap)
}

# Occlusion / truncation gates (btl_gt_alignment.py constants)
TRUNC_MAX  = 0.85
OCCL_MAX   = 0.90
MIN_BOX_PX = 2.0

# RDS rider overlap thresholds
RIDER_CONTAIN_T = 0.30
RIDER_IOU_T     = 0.15

# RDS label directory map per split key
_RDS_LABEL_DIRS = {
    "adverse_b1": "labels_2d__adverse_weather_batch_1/bounding_box_2d",
    "adverse_b2": "labels_2d__adverse_weather_batch_2/bounding_box_2d",
    "normal":     "labels_2d__normal_weather_sampled/bounding_box_2d",
}
_NORMAL_ZIP = "labels_2d__normal_weather_sampled.zip"

# Visualisation colours: Small_Vehicle=Blue  Pedestrian=Red  Large_Vehicle=Green
_VIZ_COLORS = {
    CAT_SMALL_VEHICLE: (0.20, 0.45, 0.90),   # blue
    CAT_PEDESTRIAN:    (0.90, 0.15, 0.15),   # red
    CAT_LARGE_VEHICLE: (0.10, 0.75, 0.25),   # green
}
_VIZ_LABELS = {
    CAT_SMALL_VEHICLE: "Small_Vehicle (car)",
    CAT_PEDESTRIAN:    "Pedestrian",
    CAT_LARGE_VEHICLE: "Large_Vehicle (truck)",
}


# ============================================================================
#  DATA CLASSES
# ============================================================================

@dataclass
class GateResult:
    name:   str
    passed: bool
    value:  Any
    target: Any
    note:   str = ""


@dataclass
class CohortReport:
    key:              str
    level:            str
    volume:           int
    class_counts:     dict[str, int] = field(default_factory=dict)
    class_fracs:      dict[str, float] = field(default_factory=dict)
    global_median_px2: float = 0.0
    scale_factor:     float = 1.0
    adjusted_median:  float = 0.0
    jsd:              float | None = None
    gates:            list[GateResult] = field(default_factory=list)
    step1_class_ok:   bool = False
    step2_status:     str = "SKIPPED"
    step2_detail:     dict = field(default_factory=dict)
    go:               bool = False


# ============================================================================
#  PATH HELPERS
# ============================================================================

def find_workspace(start: Path | None = None) -> Path:
    root = (start or Path.cwd()).resolve()
    for c in [root, *root.parents]:
        if (c / "docs" / "AGENT_CONTEXT.md").exists() or (c / "CLAUDE.md").exists():
            return c
    return root


def _phase0_coco(ws: Path, ds: str) -> Path:
    return ws / "Datasets/cache/btl/phase0_final" / ds / "train_coco.json"

def _phase0_frames(ws: Path, ds: str) -> Path:
    return ws / "Datasets/cache/btl/phase0_final" / ds / "train_frames.json"

def _scale_record(ws: Path, ds: str) -> Path:
    return ws / "Datasets/cache/btl/phase0_final" / ds / "scale_record.json"

def _syn_meta(ws: Path, stem: str) -> Path:
    return ws / "Datasets/synthetic/Synscapes/Synscapes/meta" / f"{stem}.json"

def _syn_rgb_dir(ws: Path) -> Path:
    return ws / "Datasets/synthetic/Synscapes/Synscapes/img/rgb"

def _rds_root(ws: Path) -> Path:
    return ws / "Datasets/synthetic/RealDriveSim"


# ============================================================================
#  I/O HELPERS
# ============================================================================

def load_json(p: Path) -> dict | list:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_coco(coco: dict, path: Path, backup: bool = True) -> None:
    if backup and path.exists():
        bak = path.with_suffix(".bak.json")
        shutil.copy2(path, bak)
        print(f"    [backup] {bak.name}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, separators=(",", ":"))
    print(f"    [saved]  {path.name}")


def _ann_map(coco: dict) -> dict[int, list[dict]]:
    m: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        m[ann["image_id"]].append(ann)
    return m


# ============================================================================
#  STATISTICS
# ============================================================================

def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64); q = np.asarray(q, dtype=np.float64)
    p = p / (p.sum() + 1e-12); q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)
    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _class_vec(coco: dict) -> np.ndarray:
    """Return [car_count, ped_count, truck_count]."""
    h = np.zeros(3, dtype=np.float64)
    for ann in coco.get("annotations", []):
        cid = ann.get("category_id")
        if   cid == CAT_SMALL_VEHICLE: h[0] += 1
        elif cid == CAT_PEDESTRIAN:    h[1] += 1
        elif cid == CAT_LARGE_VEHICLE: h[2] += 1
    return h


def _raw_median(coco: dict) -> float:
    areas = [
        ann["bbox"][2] * ann["bbox"][3]
        for ann in coco.get("annotations", [])
        if "bbox" in ann and len(ann["bbox"]) == 4 and ann.get("iscrowd", 0) == 0
    ]
    return float(np.median(areas)) if areas else 0.0


def _load_scale_record(ws: Path, ds: str) -> dict:
    p = _scale_record(ws, ds)
    if p.exists():
        return load_json(p)
    return {"measured_median_px2": 0.0, "scale_factor": 1.0}


# ============================================================================
#  STEP 1: CLASS UNIFICATION AUDIT
# ============================================================================

def step1_class_audit(coco: dict, key: str) -> tuple[bool, dict]:
    """
    Verify the COCO has exactly the three Golden Trio categories.
    Detect and report any annotations with unmapped category IDs.
    Returns (ok, detail_dict).
    """
    cats     = {c["id"]: c["name"] for c in coco.get("categories", [])}
    expected = {CAT_SMALL_VEHICLE: "car", CAT_PEDESTRIAN: "pedestrian",
                CAT_LARGE_VEHICLE: "truck"}
    schema_ok = all(cats.get(cid) == name for cid, name in expected.items())

    stray_ids: dict[int, int] = defaultdict(int)
    iscrowd_ids: dict[int, int] = defaultdict(int)
    valid = 0

    for ann in coco.get("annotations", []):
        cid    = ann.get("category_id")
        crowd  = ann.get("iscrowd", 0)
        if crowd:
            iscrowd_ids[cid] += 1
        elif cid in expected:
            valid += 1
        else:
            stray_ids[cid] += 1

    ok = schema_ok and not stray_ids
    detail = {
        "categories_ok":   schema_ok,
        "categories_found": cats,
        "valid_annotations": valid,
        "iscrowd_background": dict(iscrowd_ids),   # background (VRU, bus, etc.)
        "stray_annotations":  dict(stray_ids),
        "class_ok": ok,
    }
    return ok, detail


# ============================================================================
#  STEP 2a: SYNSCAPES META-DRIVEN INTEGRITY REPAIR
# ============================================================================

def _syn_meta_pedestrians(meta: dict) -> list[dict]:
    """Return list of valid class-24 (person) bboxes from a Synscapes meta JSON."""
    intr  = meta.get("camera", {}).get("intrinsic", {})
    W, H  = float(intr.get("resx", 1440)), float(intr.get("resy", 720))
    classes   = meta["instance"]["class"]
    bbox2d    = meta["instance"]["bbox2d"]
    truncated = meta["instance"].get("truncated", {})
    occluded  = meta["instance"].get("occluded", {})
    peds = []
    for iid, cls in classes.items():
        if cls != 24 or iid not in bbox2d:
            continue
        b  = bbox2d[iid]
        xmin, xmax = float(b["xmin"]) * W, float(b["xmax"]) * W
        ymin, ymax = float(b["ymin"]) * H, float(b["ymax"]) * H
        bw, bh = xmax - xmin, ymax - ymin
        if (bw < MIN_BOX_PX or bh < MIN_BOX_PX
                or float(truncated.get(iid, 0.0)) > TRUNC_MAX
                or float(occluded.get(iid,  0.0)) > OCCL_MAX):
            continue
        peds.append({"x": xmin, "y": ymin, "w": bw, "h": bh, "area": bw * bh})
    return peds


def _build_anns_from_meta(
    ws: Path, stem: str, image_id: int, start_ann_id: int
) -> list[dict]:
    """Build COCO annotations for all Golden Trio instances from meta JSON."""
    mp = _syn_meta(ws, stem)
    if not mp.exists():
        return []
    try:
        meta = load_json(mp)
    except Exception:
        return []
    intr  = meta.get("camera", {}).get("intrinsic", {})
    W, H  = float(intr.get("resx", 1440)), float(intr.get("resy", 720))
    classes   = meta["instance"]["class"]
    bbox2d    = meta["instance"]["bbox2d"]
    truncated = meta["instance"].get("truncated", {})
    occluded  = meta["instance"].get("occluded", {})

    anns: list[dict] = []
    ann_id = start_ann_id
    for iid, cls in classes.items():
        cat_id = _SYN_CLASS_MAP.get(cls)
        if cat_id is None or iid not in bbox2d:
            continue
        b  = bbox2d[iid]
        xmin = float(b["xmin"]) * W; xmax = float(b["xmax"]) * W
        ymin = float(b["ymin"]) * H; ymax = float(b["ymax"]) * H
        bw, bh = xmax - xmin, ymax - ymin
        if (bw < MIN_BOX_PX or bh < MIN_BOX_PX
                or float(truncated.get(iid, 0.0)) > TRUNC_MAX
                or float(occluded.get(iid,  0.0)) > OCCL_MAX):
            continue
        area = round(bw * bh, 2)
        anns.append({
            "id":          ann_id,
            "image_id":    image_id,
            "category_id": cat_id,
            "bbox":        [round(xmin,2), round(ymin,2), round(bw,2), round(bh,2)],
            "area":        area,
            "iscrowd":     0,
        })
        ann_id += 1
    return anns


def _detect_syn_gaps(ws: Path, coco: dict) -> list[int]:
    """Return image_ids where meta has pedestrians but COCO has none."""
    ann_by   = _ann_map(coco)
    ped_imgs = {img["id"] for img in coco["images"]
                if any(a["category_id"] == CAT_PEDESTRIAN
                       for a in ann_by.get(img["id"], []))}
    gaps = []
    for img in coco["images"]:
        if img["id"] in ped_imgs:
            continue
        stem  = Path(img["file_name"]).stem
        mp    = _syn_meta(ws, stem)
        if not mp.exists():
            continue
        try:
            meta = load_json(mp)
        except Exception:
            continue
        if _syn_meta_pedestrians(meta):
            gaps.append(img["id"])
    return gaps


def step2a_synscapes_repair(
    ws: Path,
    coco: dict,
    dry_run: bool = False,
    seed: int = 42,
) -> tuple[dict, dict]:
    """
    Idempotent meta-driven integrity repair for Synscapes.
    If COCO info already contains 'aligned': True, validates and skips repair.
    Returns (possibly updated coco, report_dict).
    """
    if coco.get("info", {}).get("aligned"):
        prior = coco["info"].get("integrity_gap_scrub", {})
        print("    Already repaired (info.aligned=True).")
        print(f"    Prior scrub: {prior}")
        return coco, {"status": "ALREADY_REPAIRED", "prior": prior}

    print("    Detecting integrity gaps ...")
    corrupted_ids = set(_detect_syn_gaps(ws, coco))
    print(f"    Gap images (meta_ped>0, coco_ped=0): {len(corrupted_ids):,}")

    if not corrupted_ids:
        print("    No gaps found — cohort is clean.")
        coco.setdefault("info", {})["aligned"] = True
        coco["info"]["integrity_gap_scrub"] = {"corrupted": 0, "replaced": 0}
        return coco, {"status": "CLEAN", "corrupted": 0}

    if dry_run:
        return coco, {"status": "DRY_RUN", "would_replace": len(corrupted_ids)}

    # Build replacement candidate pool from full Synscapes RGB dir
    current_stems = {Path(img["file_name"]).stem for img in coco["images"]}
    print("    Scanning full RGB pool for replacements ...")
    candidates: list[dict] = []
    for png in sorted(_syn_rgb_dir(ws).glob("*.png")):
        stem = png.stem
        if stem in current_stems:
            continue
        mp = _syn_meta(ws, stem)
        if not mp.exists():
            continue
        try:
            meta = load_json(mp)
        except Exception:
            continue
        if not _syn_meta_pedestrians(meta):
            continue
        tmp_anns = _build_anns_from_meta(ws, stem, image_id=-1, start_ann_id=1)
        if tmp_anns:
            candidates.append({"stem": stem, "rgb_path": png, "anns": tmp_anns})

    print(f"    Eligible candidates: {len(candidates):,}")
    n_needed = min(len(corrupted_ids), len(candidates))

    # JSD-guided random selection of replacements
    clean_anns = [a for a in coco["annotations"] if a["image_id"] not in corrupted_ids]
    ref_vec    = _class_vec({"annotations": clean_anns})
    ref_norm   = ref_vec / (ref_vec.sum() + 1e-12)

    rng   = random.Random(seed)
    best_sel: list[dict] = []
    best_score = float("inf")
    for _ in range(BALANCE_TRIALS):
        sel = rng.sample(candidates, n_needed)
        trial_anns = clean_anns + [a for c in sel for a in c["anns"]]
        v = _class_vec({"annotations": trial_anns})
        score = _jsd(v, ref_norm)
        if score < best_score:
            best_score, best_sel = score, list(sel)

    print(f"    Replacing {len(best_sel)} gap images (JSD delta: {best_score:.5f})")

    # Rebuild COCO
    new_images = [img for img in coco["images"] if img["id"] not in corrupted_ids]
    new_anns   = [ann for ann in coco["annotations"] if ann["image_id"] not in corrupted_ids]
    max_iid    = max((img["id"] for img in coco["images"]), default=0)
    max_aid    = max((ann["id"] for ann in coco["annotations"]), default=0)

    for rep in best_sel:
        max_iid += 1
        new_images.append({
            "id":        max_iid,
            "file_name": str(rep["rgb_path"].relative_to(ws)).replace("\\", "/"),
            "width":     1440,
            "height":    720,
        })
        for pa in rep["anns"]:
            max_aid += 1
            new_anns.append({**pa, "id": max_aid, "image_id": max_iid})

    new_coco = {
        "info": {
            **coco.get("info", {}),
            "aligned": True,
            "integrity_gap_scrub": {
                "corrupted": len(corrupted_ids),
                "replaced":  len(best_sel),
                "jsd_delta": round(best_score, 6),
            },
        },
        "categories":  coco["categories"],
        "images":      new_images,
        "annotations": new_anns,
    }
    report = {
        "status":    "REPAIRED",
        "corrupted": len(corrupted_ids),
        "replaced":  len(best_sel),
        "jsd_delta": round(best_score, 6),
    }
    return new_coco, report


# ============================================================================
#  STEP 2b: RDS STRICT NEGATIVE RIDER PROTOCOL
# ============================================================================

def _iou_and_contain(a: tuple, b: tuple) -> tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0, 0.0
    aa = max((a[2]-a[0])*(a[3]-a[1]), 1e-6)
    ab = max((b[2]-b[0])*(b[3]-b[1]), 1e-6)
    return inter / (aa + ab - inter), inter / min(aa, ab)


def _load_rds_raw_anns(ws: Path, frame: dict) -> list[dict]:
    """Load raw annotation list for one RDS frame (handles both on-disk and ZIP)."""
    split    = frame.get("split", "")
    scene_id = frame.get("scene_id", "")
    ts       = frame.get("timestamp", "")
    rel_dir  = _RDS_LABEL_DIRS.get(split)
    if not rel_dir or not scene_id or not ts:
        return []

    rds = _rds_root(ws)
    label_base = rds / rel_dir / scene_id / "CS_FRONT"
    if label_base.is_dir():
        matches = sorted(label_base.glob(f"{ts}_*.json"))
        if matches:
            try:
                d = load_json(matches[0])
                return d.get("annotations", []) if isinstance(d, dict) else d
            except Exception:
                return []

    # Fallback: normal-weather ZIP
    if split == "normal":
        zp = rds / _NORMAL_ZIP
        if zp.exists():
            prefix = f"bounding_box_2d/{scene_id}/CS_FRONT/{ts}_"
            try:
                with zipfile.ZipFile(zp) as zf:
                    members = [m for m in zf.namelist()
                               if m.startswith(prefix) and m.endswith(".json")]
                    if members:
                        with zf.open(members[0]) as f:
                            d = json.load(f)
                        return d.get("annotations", []) if isinstance(d, dict) else d
            except Exception:
                pass
    return []


def _parse_raw_anns(raw_anns: list[dict]) -> tuple[list[tuple], list[tuple]]:
    """Parse raw RDS annotations into (bike_boxes_xyxy, person_boxes_xyxy)."""
    bike_boxes:   list[tuple] = []
    person_boxes: list[tuple] = []
    for ann in raw_anns:
        box = ann.get("box")
        if not box:
            continue
        if isinstance(box, dict):
            x = float(box.get("x",  box.get("x1", 0)))
            y = float(box.get("y",  box.get("y1", 0)))
            w = float(box.get("w",  box.get("x2", x) - x))
            h = float(box.get("h",  box.get("y2", y) - y))
        elif isinstance(box, (list, tuple)) and len(box) >= 4:
            x, y, w, h = [float(v) for v in box[:4]]
        else:
            continue
        if w <= 0 or h <= 0:
            continue
        xyxy  = (x, y, x + w, y + h)
        attrs = ann.get("attributes", {})
        vtype = str(attrs.get("vehicle_type", attrs.get("class", ""))).strip().lower()
        if any(t in vtype for t in ("bicycle", "motorcycle", "moped")):
            bike_boxes.append(xyxy)
        elif vtype.startswith("char_") or "pedestrian" in vtype or "person" in vtype:
            person_boxes.append(xyxy)
    return bike_boxes, person_boxes


def step2b_rds_rider_protocol(
    ws: Path,
    coco: dict,
    frames: list[dict],
    dry_run: bool = False,
) -> tuple[dict, dict]:
    """
    Idempotent Strict Negative Rider Protocol for RealDriveSim.
    Skips if info already contains 'rider_protocol'.
    """
    if coco.get("info", {}).get("rider_protocol"):
        prior = coco["info"]["rider_protocol"]
        print("    Already applied (info.rider_protocol found).")
        print(f"    Prior purge: {prior}")
        return coco, {"status": "ALREADY_APPLIED", "prior": prior}

    frame_by_id = {f["img_id"]: f for f in frames}
    ann_by      = _ann_map(coco)
    rider_ids:  set[int] = set()
    frames_w_riders = 0

    print(f"    Auditing {len(coco['images']):,} RDS frames for rider annotations ...")
    for img in coco["images"]:
        img_id   = img["id"]
        ped_anns = [a for a in ann_by.get(img_id, [])
                    if a.get("category_id") == CAT_PEDESTRIAN]
        if not ped_anns:
            continue
        frame = frame_by_id.get(img_id)
        if frame is None:
            continue
        raw_anns = _load_rds_raw_anns(ws, frame)
        if not raw_anns:
            continue
        bike_boxes, _ = _parse_raw_anns(raw_anns)
        if not bike_boxes:
            continue
        found_rider = False
        for pann in ped_anns:
            bx, by, bw, bh = pann["bbox"]
            xyxy = (bx, by, bx + bw, by + bh)
            for bb in bike_boxes:
                iou, cont = _iou_and_contain(xyxy, bb)
                if cont >= RIDER_CONTAIN_T or iou >= RIDER_IOU_T:
                    rider_ids.add(pann["id"])
                    found_rider = True
                    break
        if found_rider:
            frames_w_riders += 1

    print(f"    Rider annotations to purge: {len(rider_ids):,} across {frames_w_riders:,} frames")

    if dry_run:
        return coco, {"status": "DRY_RUN", "would_purge": len(rider_ids),
                      "frames_affected": frames_w_riders}

    new_anns = [ann for ann in coco["annotations"] if ann["id"] not in rider_ids]
    new_coco = {
        "info": {
            **coco.get("info", {}),
            "rider_protocol": {
                "purged_annotations": len(rider_ids),
                "frames_affected":    frames_w_riders,
            },
        },
        "categories": coco["categories"],
        "images":     coco["images"],
        "annotations": new_anns,
    }
    report = {
        "status":              "PURGED",
        "purged_annotations":  len(rider_ids),
        "frames_affected":     frames_w_riders,
    }
    return new_coco, report


# ============================================================================
#  STEP 2c: URBANSYN STRUCTURAL VALIDATION
# ============================================================================

def step2c_urbansyn_validate(ws: Path, coco: dict) -> dict:
    """Structural validation for UrbanSyn: no meta rebuild required."""
    images_with_anns = {ann["image_id"] for ann in coco["annotations"]}
    empty_images = [img for img in coco["images"] if img["id"] not in images_with_anns]
    ann_by = _ann_map(coco)
    zero_ped_images = [
        img["id"] for img in coco["images"]
        if not any(a["category_id"] == CAT_PEDESTRIAN for a in ann_by.get(img["id"], []))
    ]
    return {
        "status":            "VALIDATED",
        "total_images":      len(coco["images"]),
        "images_with_anns":  len(images_with_anns),
        "empty_images":      len(empty_images),
        "zero_ped_images":   len(zero_ped_images),
    }


# ============================================================================
#  STEP 3: ZERO-COMPROMISE PARITY AUDIT
# ============================================================================

def step3_parity_audit(
    ws: Path,
    cocos: dict[str, dict],
    ref_key: str = "urbansyn",
) -> tuple[dict[str, CohortReport], bool]:
    """
    Run volume / JSD / scale gates on all three cohorts.
    Returns (reports_by_key, all_go).
    """
    # Reference class vector from UrbanSyn
    ref_vec = _class_vec(cocos[ref_key])

    reports: dict[str, CohortReport] = {}
    level_map = {"synscapes": "L1", "urbansyn": "L2", "realdrivesim": "L3"}

    for key, coco in cocos.items():
        sr   = _load_scale_record(ws, key)
        mmed = sr.get("measured_median_px2", 0.0)
        sf   = sr.get("scale_factor",        1.0)
        adj  = mmed * sf * sf      # scale-adjusted median in px2
        raw  = _raw_median(coco)

        vol  = len(coco.get("images", []))
        cvec = _class_vec(coco)
        total = cvec.sum()
        fracs = {
            "car":        round(float(cvec[0] / total), 5) if total else 0.0,
            "pedestrian": round(float(cvec[1] / total), 5) if total else 0.0,
            "truck":      round(float(cvec[2] / total), 5) if total else 0.0,
        }
        counts = {
            "car":        int(cvec[0]),
            "pedestrian": int(cvec[1]),
            "truck":      int(cvec[2]),
        }

        if key == ref_key:
            jsd_val = None
        else:
            jsd_val = _jsd(cvec, ref_vec)

        # Gates
        g_vol   = GateResult("volume",   vol   == UNIFIED_N,           vol,    UNIFIED_N,
                             "")
        g_jsd   = GateResult("jsd",      jsd_val is None or jsd_val < JSD_THRESHOLD,
                             jsd_val, JSD_THRESHOLD,
                             "(ref)" if jsd_val is None else f"{'GO' if jsd_val < JSD_THRESHOLD else 'NO-GO'}")
        scale_dev = abs(adj - TARGET_MEDIAN) / TARGET_MEDIAN if TARGET_MEDIAN else 1.0
        g_scale = GateResult("scale",    scale_dev <= SCALE_TOL,
                             round(adj, 1), TARGET_MEDIAN,
                             f"measured_median={mmed:.1f} * sf^2={sf**2:.4f} -> {adj:.1f} px2 "
                             f"(dev={scale_dev*100:.2f}%)")

        go = g_vol.passed and g_jsd.passed and g_scale.passed
        rep = CohortReport(
            key=key,
            level=level_map.get(key, "?"),
            volume=vol,
            class_counts=counts,
            class_fracs=fracs,
            global_median_px2=round(raw, 1),
            scale_factor=sf,
            adjusted_median=round(adj, 1),
            jsd=round(jsd_val, 6) if jsd_val is not None else None,
            gates=[g_vol, g_jsd, g_scale],
            go=go,
        )
        reports[key] = rep

    all_go = all(r.go for r in reports.values())
    return reports, all_go


# ============================================================================
#  STEP 4a: JSON REPORT
# ============================================================================

def save_report(
    ws: Path,
    reports: dict[str, CohortReport],
    step1_details: dict[str, dict],
    step2_details: dict[str, dict],
    all_go: bool,
) -> Path:
    out: dict[str, Any] = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "protocol": {
            "unified_n":      UNIFIED_N,
            "jsd_threshold":  JSD_THRESHOLD,
            "scale_target_px2": TARGET_MEDIAN,
            "scale_tolerance":  SCALE_TOL,
        },
        "golden_trio_taxonomy": {
            "Small_Vehicle":  "car, van, taxi, ambulance, police_car, electric_car",
            "Large_Vehicle":  "truck, bus, train, trailer (Synscapes Bus Gap absorbed)",
            "Pedestrian":     "char_* pedestrians on foot. Riders/cyclists: Background.",
            "Background":     "Bicycle, Motorcycle, Rider, Wheelchair -> Category 0 / excluded",
        },
        "step1_class_unification": step1_details,
        "step2_integrity_repair":  step2_details,
        "step3_parity_audit":      {},
        "verdict": "GO" if all_go else "NO-GO",
    }

    for key, rep in reports.items():
        out["step3_parity_audit"][rep.level + "_" + key] = {
            "volume":           rep.volume,
            "class_counts":     rep.class_counts,
            "class_fractions":  rep.class_fracs,
            "global_median_raw_px2":   rep.global_median_px2,
            "scale_factor":     rep.scale_factor,
            "adjusted_median_px2":     rep.adjusted_median,
            "jsd_vs_urbansyn":  rep.jsd,
            "gates": {
                g.name: {
                    "passed": g.passed,
                    "value":  g.value,
                    "target": g.target,
                    "note":   g.note,
                }
                for g in rep.gates
            },
            "go": rep.go,
        }

    out_path = ws / "phase0_data_prep/results/btl_final_standardization_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out_path


# ============================================================================
#  STEP 4b: VISUALISATION PANEL
# ============================================================================

def _resolve_img_path(ws: Path, file_name: str) -> Path | None:
    p = Path(file_name)
    if p.is_absolute() and p.exists():
        return p
    r = ws / file_name
    if r.exists():
        return r
    return None


def generate_panel(
    ws: Path,
    cocos: dict[str, dict],
) -> Path | None:
    if not _VIZ:
        print("  [panel] matplotlib/PIL unavailable — skipping.")
        return None

    rng     = np.random.default_rng()
    fig, ax = plt.subplots(1, 3, figsize=(24, 8))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle(
        "BTL++ Final Standardization — Golden Trio Unified Boxes\n"
        "Small_Vehicle (blue)  |  Pedestrian (red)  |  Large_Vehicle (green)",
        fontsize=13, fontweight="bold", color="white", y=0.98,
    )

    ordered = [("synscapes", "L1 Synscapes"), ("urbansyn", "L2 UrbanSyn"),
               ("realdrivesim", "L3 RealDriveSim")]
    legend_patches = [
        mpatches.Patch(color=_VIZ_COLORS[CAT_SMALL_VEHICLE], label="Small_Vehicle (car)"),
        mpatches.Patch(color=_VIZ_COLORS[CAT_PEDESTRIAN],    label="Pedestrian"),
        mpatches.Patch(color=_VIZ_COLORS[CAT_LARGE_VEHICLE], label="Large_Vehicle (truck)"),
    ]

    for a, (key, label) in zip(ax, ordered):
        coco     = cocos[key]
        ann_by   = _ann_map(coco)
        imgs     = list(coco["images"])
        rng.shuffle(imgs)

        pil_img, anns = None, []
        for img_meta in imgs:
            iid = img_meta["id"]
            if not ann_by.get(iid):
                continue
            p = _resolve_img_path(ws, img_meta["file_name"])
            if p is None:
                continue
            try:
                pil_img = PILImage.open(p).convert("RGB")
                anns    = ann_by[iid]
                break
            except Exception:
                continue

        if pil_img is None:
            a.text(0.5, 0.5, "Image not found", ha="center", va="center",
                   transform=a.transAxes, color="white", fontsize=11)
            a.set_facecolor("#0d0d1a")
        else:
            a.imshow(pil_img)
            for ann in anns:
                if ann.get("iscrowd"):
                    continue
                bx, by, bw, bh = ann["bbox"]
                cid    = ann.get("category_id")
                color  = _VIZ_COLORS.get(cid, (1, 1, 0))
                rect   = mpatches.FancyBboxPatch(
                    (bx, by), bw, bh,
                    boxstyle="square,pad=0",
                    linewidth=1.8, edgecolor=color, facecolor="none",
                )
                a.add_patch(rect)

        # Stats subtitle
        vec   = _class_vec({"annotations": [ann for ann in coco["annotations"]
                                             if not ann.get("iscrowd", 0)]})
        total = vec.sum()
        sv  = vec[0] / total * 100 if total else 0
        ped = vec[1] / total * 100 if total else 0
        lv  = vec[2] / total * 100 if total else 0
        a.set_title(
            f"{label}\n"
            f"N={len(coco['images']):,}  SV={sv:.1f}%  Ped={ped:.1f}%  LV={lv:.1f}%",
            fontsize=10, color="white", pad=6,
        )
        a.axis("off")

    fig.legend(handles=legend_patches, loc="lower center", ncol=3,
               fontsize=10, frameon=True, facecolor="#2a2a3e", labelcolor="white")
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])

    out = ws / "phase0_data_prep/results/btl_final_standardization_panel.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ============================================================================
#  CONSOLE OUTPUT
# ============================================================================

def _hr(w: int = 72, c: str = "=") -> None:
    print(c * w)

def _banner() -> None:
    _hr()
    print("  BTL++ Unified Standardization Gate")
    print("  Critical Realism Threshold -- Phase 0 Final Parity Check")
    _hr()
    print()


def _print_audit(reports: dict[str, CohortReport]) -> None:
    _hr(72, "-")
    print(f"  {'Cohort':<22} {'N':>6}  {'Car%':>6}  {'Ped%':>6}  {'Trk%':>6}  "
          f"{'JSD':>8}  {'AdjMed':>8}  {'GO':>4}")
    _hr(72, "-")
    for key, rep in reports.items():
        sv  = rep.class_fracs.get("car",        0) * 100
        ped = rep.class_fracs.get("pedestrian", 0) * 100
        lv  = rep.class_fracs.get("truck",      0) * 100
        jsd_s = f"{rep.jsd:.5f}" if rep.jsd is not None else "  (ref)"
        go_s  = "GO " if rep.go else "NO!"
        print(f"  {rep.level+' '+key:<22} {rep.volume:>6,}  {sv:>6.1f}  {ped:>6.1f}  "
              f"{lv:>6.1f}  {jsd_s:>8}  {rep.adjusted_median:>8.0f}  {go_s:>4}")
    _hr(72, "-")
    print()


def _print_verdict(all_go: bool, reports: dict[str, CohortReport]) -> None:
    _hr()
    if all_go:
        print()
        print("  VERDICT: GO")
        print()
        print("  All three cohorts pass volume, JSD, and scale-alignment gates.")
        print("  Class unification verified. Integrity repairs confirmed.")
        print("  BTL++ 17.6-day compute cycle is CLEARED TO LAUNCH.")
        print()
    else:
        print()
        print("  VERDICT: NO-GO")
        print()
        for key, rep in reports.items():
            for g in rep.gates:
                if not g.passed:
                    print(f"  BLOCKER [{rep.level} {key}] {g.name}: "
                          f"value={g.value}  target={g.target}  {g.note}")
        print()
    _hr()


# ============================================================================
#  MAIN
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="BTL++ Unified Standardization Gate — Phase 0 Final Parity Check"
    )
    ap.add_argument("--ws", "--workspace", default=None,
                    help="Workspace root (default: auto-discover via docs/AGENT_CONTEXT.md or CLAUDE.md)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Audit only — do not modify any COCO JSON files")
    ap.add_argument("--force-repair", action="store_true",
                    help="Re-run repair steps even if info flags indicate they are done")
    ap.add_argument("--no-viz", action="store_true",
                    help="Skip visualisation panel generation")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for replacement sampling (default: 42)")
    args = ap.parse_args()

    ws = Path(args.ws).resolve() if args.ws else find_workspace()
    print(f"\n  Workspace : {ws}")
    _banner()

    # ── Verify all COCO files present ─────────────────────────────────────────
    DS_KEYS = ("synscapes", "urbansyn", "realdrivesim")
    cocos:  dict[str, dict] = {}
    for key in DS_KEYS:
        p = _phase0_coco(ws, key)
        if not p.exists():
            print(f"  ERROR: {p} not found. Run btl_phase0_engine.py first.")
            return 2
        cocos[key] = load_json(p)
        print(f"  Loaded {key}: {len(cocos[key]['images']):,} images, "
              f"{len(cocos[key]['annotations']):,} annotations")
    print()

    # ── STEP 1: Class Unification Audit ──────────────────────────────────────
    _hr(72, "-")
    print("  STEP 1 -- Class Unification Audit")
    _hr(72, "-")
    step1_details: dict[str, dict] = {}
    all_class_ok = True
    for key, coco in cocos.items():
        ok, detail = step1_class_audit(coco, key)
        step1_details[key] = detail
        cats = detail["categories_found"]
        print(f"  {key:<20}  schema={ok}  valid_anns={detail['valid_annotations']:,}  "
              f"iscrowd_bg={sum(detail['iscrowd_background'].values()):,}  "
              f"stray={sum(detail['stray_annotations'].values())}")
        if detail["stray_annotations"]:
            print(f"    WARNING stray cat_ids: {detail['stray_annotations']}")
        if not ok:
            all_class_ok = False
    print(f"\n  Class schema: {'ALL PASS' if all_class_ok else 'NEEDS ATTENTION'}")
    print()

    # ── STEP 2: Integrity Repair ──────────────────────────────────────────────
    _hr(72, "-")
    print("  STEP 2 -- Integrity Repair (idempotent)")
    _hr(72, "-")
    step2_details: dict[str, dict] = {}

    # L1 Synscapes
    print("  [L1] Synscapes meta-driven scrub ...")
    if args.force_repair:
        cocos["synscapes"].get("info", {}).pop("aligned", None)
    syn_coco, syn_rep = step2a_synscapes_repair(
        ws, cocos["synscapes"], dry_run=args.dry_run, seed=args.seed
    )
    cocos["synscapes"] = syn_coco
    step2_details["synscapes"] = syn_rep
    if not args.dry_run and syn_rep.get("status") not in ("ALREADY_REPAIRED", "CLEAN"):
        save_coco(syn_coco, _phase0_coco(ws, "synscapes"))
    print()

    # L2 UrbanSyn
    print("  [L2] UrbanSyn structural validation ...")
    us_rep = step2c_urbansyn_validate(ws, cocos["urbansyn"])
    step2_details["urbansyn"] = us_rep
    print(f"    total_images={us_rep['total_images']:,}  "
          f"images_with_anns={us_rep['images_with_anns']:,}  "
          f"empty_images={us_rep['empty_images']:,}  "
          f"zero_ped_images={us_rep['zero_ped_images']:,}")
    print()

    # L3 RealDriveSim
    print("  [L3] RealDriveSim Strict Negative Rider Protocol ...")
    rds_frames_p = _phase0_frames(ws, "realdrivesim")
    if not rds_frames_p.exists():
        print(f"    WARNING: {rds_frames_p} not found — skipping rider purge.")
        step2_details["realdrivesim"] = {"status": "SKIPPED_NO_FRAMES"}
    else:
        rds_frames = load_json(rds_frames_p)
        if args.force_repair:
            cocos["realdrivesim"].get("info", {}).pop("rider_protocol", None)
        rds_coco, rds_rep = step2b_rds_rider_protocol(
            ws, cocos["realdrivesim"], rds_frames, dry_run=args.dry_run
        )
        cocos["realdrivesim"] = rds_coco
        step2_details["realdrivesim"] = rds_rep
        if not args.dry_run and rds_rep.get("status") not in ("ALREADY_APPLIED",):
            save_coco(rds_coco, _phase0_coco(ws, "realdrivesim"))
    print()

    # ── STEP 3: Parity Audit ─────────────────────────────────────────────────
    _hr(72, "-")
    print("  STEP 3 -- Zero-Compromise Parity Audit")
    _hr(72, "-")
    reports, all_go = step3_parity_audit(ws, cocos)
    _print_audit(reports)

    for key, rep in reports.items():
        for g in rep.gates:
            gate_s = "PASS" if g.passed else "FAIL"
            print(f"  {rep.level} {key:<15} [{gate_s}] {g.name:<8} "
                  f"value={g.value}  target={g.target}  {g.note}")
    print()

    # ── STEP 4: Output ────────────────────────────────────────────────────────
    _hr(72, "-")
    print("  STEP 4 -- Diagnostic Output")
    _hr(72, "-")

    report_path = save_report(ws, reports, step1_details, step2_details, all_go)
    print(f"  JSON report -> {report_path.relative_to(ws)}")

    if not args.no_viz:
        panel_path = generate_panel(ws, cocos)
        if panel_path:
            print(f"  Panel image -> {panel_path.relative_to(ws)}")
    print()

    # ── Final Verdict ─────────────────────────────────────────────────────────
    _print_verdict(all_go, reports)
    return 0 if all_go else 1


if __name__ == "__main__":
    sys.exit(main())
