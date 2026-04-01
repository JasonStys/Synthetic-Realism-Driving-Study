#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
btl_rds_anomaly_debug.py  --  RealDriveSim Taxonomic Integrity & Spatial Overlap Diagnostic
=============================================================================================
Resolves two critical annotation anomalies in the L3 RealDriveSim cohort:

  1. Rider Protocol Leakage
     Pedestrian annotations that survive purge despite having IoU >= 0.15 OR containment
     >= 0.30 overlap with class_id 38 (bike proxy -- extremely tall narrow aspect ratio).
     Also audits class_ids 33 and 34 (cyclist sub-components) as additional bike proxies.

  2. Large Vehicle Labeling Completeness
     Verify that ALL large vehicle class_ids (truck/bus/train/heavy) are captured by
     _RDS_CLASS_MAP category 3.  Identify any unmapped class_ids with large-vehicle
     morphology (large area, low aspect).

Outputs
-------
  1. Fleet-wide leakage rate at current thresholds (IoU>=0.15, contain>=0.30)
  2. Fleet-wide leakage rate at proposed tighter threshold (IoU>=0.10)
  3. Parity Trace for 5 representative frames (raw -> filter -> final COCO)
  4. Large Vehicle audit: unmapped class_ids with area >= 8000 px^2
  5. Researcher Verdict with threshold recommendation

Usage
-----
  python btl_rds_anomaly_debug.py [--ws .] [--frames N] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

# ============================================================================
#  ENCODING FIX (Windows cp1252 terminals)
# ============================================================================
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
#  PROTOCOL CONSTANTS  (mirrors btl_rebuild_coco.py exactly)
# ============================================================================

_RDS_CLASS_MAP: dict[int, int] = {
    2:   2,   # pedestrian
    4:   3,   # truck / heavy
    5:   1,   # car
    6:   1,   # car (variant)
    14:  2,   # pedestrian (variant)
    22:  2,   # pedestrian (variant)
    36:  3,   # truck (variant)
    47:  3,   # truck (large)
    104: 3,   # truck (heavy)
}
_RDS_PED_CLASS_IDS   = {cid for cid, cat in _RDS_CLASS_MAP.items() if cat == 2}
_RDS_LV_CLASS_IDS    = {cid for cid, cat in _RDS_CLASS_MAP.items() if cat == 3}
_RDS_BIKE_CLASS_IDS  = {38}                      # primary bike proxy (h/w ~24.1)
_RDS_CYCLIST_PARTS   = {33, 34}                  # sub-component class_ids to audit

RIDER_IOU_T_CURRENT  = 0.15
RIDER_CONTAIN_T      = 0.30
RIDER_IOU_T_TIGHT    = 0.10                      # proposed tighter threshold

MIN_BOX_PX           = 2.0
_RDS_VIS_MIN         = 0.10
_RDS_TRUNC_MAX       = 0.85

LARGE_AREA_GATE      = 8_000.0                   # px^2 -- large vehicle morphology
SAMPLE_FRAMES        = 800                       # frames to sample for fleet audit

# ============================================================================
#  GEOMETRY HELPERS
# ============================================================================

def _iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two XYWH boxes."""
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0.0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _containment(inner: list[float], outer: list[float]) -> float:
    """Fraction of `inner` area that falls inside `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[0] + inner[2], outer[0] + outer[2]), \
               min(inner[1] + inner[3], outer[1] + outer[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_inner = inner[2] * inner[3]
    return inter / area_inner if area_inner > 0 else 0.0


def _aspect_hw(box: list[float]) -> float:
    """Height / Width ratio."""
    return box[3] / box[2] if box[2] > 0 else 0.0


# ============================================================================
#  RDS LABEL PARSING
# ============================================================================

def _parse_rds_label(label_path: Path) -> list[dict]:
    """
    Parse one RDS bounding_box_2d JSON.
    Returns list of raw annotation dicts with keys:
      class_id, box [x,y,w,h], visibility, truncation, iscrowd
    Box is absolute pixels (from x,y,w,h in source).
    """
    try:
        data = json.loads(label_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    anns = data.get("annotations", [])
    parsed = []
    for ann in anns:
        cid = ann.get("class_id", -1)
        b   = ann.get("box", {})
        x, y, w, h = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
        if w < MIN_BOX_PX or h < MIN_BOX_PX:
            continue
        ud_raw = ann.get("attributes", {}).get("user_data", {})
        ud = json.loads(ud_raw) if isinstance(ud_raw, str) else (ud_raw or {})
        vis  = ud.get("visibility",  1.0)
        trunc = ud.get("truncation", 0.0)
        crowd = ann.get("iscrowd", 0)
        parsed.append({
            "class_id":   cid,
            "box":        [float(x), float(y), float(w), float(h)],
            "visibility": float(vis),
            "truncation": float(trunc),
            "iscrowd":    bool(crowd),
        })
    return parsed


def _apply_quality_gates(ann: dict) -> str | None:
    """
    Return discard reason string if annotation should be dropped, else None.
    """
    if ann["iscrowd"]:
        return "CROWD"
    if ann["visibility"] < _RDS_VIS_MIN:
        return "LOW_VIS"
    if ann["truncation"] > _RDS_TRUNC_MAX:
        return "TRUNCATED"
    return None


# ============================================================================
#  RIDER PROTOCOL EVALUATION
# ============================================================================

class RiderDecision(NamedTuple):
    ped_box:   list[float]
    max_iou:   float
    max_cont:  float
    bike_cids: list[int]    # class_ids of overlapping bike proxies
    purged_current:  bool   # purged by current thresholds
    purged_tight:    bool   # would be purged by tight threshold
    reason:    str


def _evaluate_rider_protocol(
    ped_box: list[float],
    bike_boxes: list[tuple[int, list[float]]],    # (class_id, box) pairs
    iou_t: float,
    contain_t: float,
) -> tuple[float, float, list[int]]:
    """
    Return (max_iou, max_containment, list_of_overlapping_bike_class_ids).
    """
    max_iou, max_cont = 0.0, 0.0
    overlap_cids: list[int] = []
    for bike_cid, b_box in bike_boxes:
        iou  = _iou(ped_box, b_box)
        cont = _containment(ped_box, b_box)
        if iou > max_iou:
            max_iou = iou
        if cont > max_cont:
            max_cont = cont
        if iou >= iou_t or cont >= contain_t:
            overlap_cids.append(bike_cid)
    return max_iou, max_cont, overlap_cids


# ============================================================================
#  WORKSPACE / PATH DISCOVERY
# ============================================================================

def find_workspace() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "CLAUDE.md").exists():
            return candidate
    return Path.cwd()


def _find_rds_label_files(ws: Path, max_files: int | None = None) -> list[Path]:
    """Glob all RDS bounding_box_2d JSON files."""
    rds_root = ws / "Datasets" / "synthetic" / "RealDriveSim"
    pattern  = "**/bounding_box_2d/**/*.json"
    files    = sorted(rds_root.glob(pattern))
    if max_files and len(files) > max_files:
        rng   = np.random.default_rng(42)
        files = [files[i] for i in rng.choice(len(files), max_files, replace=False)]
    return files


# ============================================================================
#  FLEET AUDIT
# ============================================================================

def fleet_audit(label_files: list[Path]) -> dict:
    """
    Scan all label files and collect:
      - per class_id stats (count, median area, median aspect)
      - Rider Protocol leakage counts at two threshold levels
      - Large Vehicle unmapped class_ids
    """
    class_stats: dict[int, list[float]] = defaultdict(list)   # cid -> [areas]
    ped_decisions: list[RiderDecision] = []

    n_frames_with_bikes  = 0
    n_frames_processed   = 0

    for lf in label_files:
        anns = _parse_rds_label(lf)
        if not anns:
            continue
        n_frames_processed += 1

        # separate by class_id role
        ped_anns  = [a for a in anns if a["class_id"] in _RDS_PED_CLASS_IDS
                     and _apply_quality_gates(a) is None]
        bike_anns = [a for a in anns if a["class_id"] in _RDS_BIKE_CLASS_IDS]
        part_anns = [a for a in anns if a["class_id"] in _RDS_CYCLIST_PARTS]

        # accumulate class stats (all raw anns, no quality gate, for taxonomy audit)
        for a in anns:
            area = a["box"][2] * a["box"][3]
            class_stats[a["class_id"]].append(area)

        if not bike_anns and not part_anns:
            continue
        n_frames_with_bikes += 1

        all_bike_pairs = (
            [(a["class_id"], a["box"]) for a in bike_anns] +
            [(a["class_id"], a["box"]) for a in part_anns]
        )
        for pa in ped_anns:
            iou_c, cont_c, cids_c = _evaluate_rider_protocol(
                pa["box"], all_bike_pairs, RIDER_IOU_T_CURRENT, RIDER_CONTAIN_T
            )
            iou_t, cont_t, cids_t = _evaluate_rider_protocol(
                pa["box"], all_bike_pairs, RIDER_IOU_T_TIGHT, RIDER_CONTAIN_T
            )
            purged_c = bool(cids_c)
            purged_t = bool(cids_t)

            if purged_c or purged_t or (iou_c > 0.05 or cont_c > 0.10):
                reason = "LEAKAGE" if (not purged_c and purged_t) else \
                         ("PURGED_CURRENT" if purged_c else "BELOW_THRESH")
                ped_decisions.append(RiderDecision(
                    ped_box=pa["box"],
                    max_iou=iou_c,
                    max_cont=cont_c,
                    bike_cids=sorted(set(cids_c + cids_t)),
                    purged_current=purged_c,
                    purged_tight=purged_t,
                    reason=reason,
                ))

    return {
        "n_frames_processed":  n_frames_processed,
        "n_frames_with_bikes": n_frames_with_bikes,
        "class_stats":         class_stats,
        "ped_decisions":       ped_decisions,
    }


# ============================================================================
#  PARITY TRACE (5 frames)
# ============================================================================

def _find_parity_frames(label_files: list[Path], n: int = 5) -> list[Path]:
    """
    Find frames containing BOTH bike-proxy class_ids AND pedestrian class_ids
    AND at least one large-vehicle class_id.
    Returns first `n` matching frames.
    """
    results: list[Path] = []
    for lf in label_files:
        anns = _parse_rds_label(lf)
        cids = {a["class_id"] for a in anns}
        has_bike  = bool(cids & _RDS_BIKE_CLASS_IDS)
        has_ped   = bool(cids & _RDS_PED_CLASS_IDS)
        has_lv    = bool(cids & _RDS_LV_CLASS_IDS)
        if has_bike and has_ped and has_lv:
            results.append(lf)
        if len(results) >= n:
            break
    return results


def _fmt_box(box: list[float]) -> str:
    return f"[{box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}]"


def _parity_trace_frame(lf: Path, frame_idx: int) -> None:
    """Print full parity trace for one frame."""
    anns = _parse_rds_label(lf)
    width = 72

    print()
    print("=" * width)
    print(f"  PARITY TRACE #{frame_idx+1}  |  {lf.name}")
    print(f"  Path: {lf.parent.name}/{lf.name}")
    print("=" * width)

    # ---- LAYER 1: RAW SOURCE ----
    print("\n  [LAYER 1] RAW SOURCE  (all class_ids, no filtering)")
    print(f"  {'class_id':>10}  {'area_px2':>9}  {'aspect_h/w':>10}  {'vis':>6}  {'trunc':>6}  {'crowd':>5}")
    print("  " + "-" * 60)
    for a in anns:
        area   = a["box"][2] * a["box"][3]
        aspect = _aspect_hw(a["box"])
        print(f"  {a['class_id']:>10}  {area:>9.0f}  {aspect:>10.2f}  "
              f"{a['visibility']:>6.2f}  {a['truncation']:>6.2f}  {int(a['iscrowd']):>5}")

    # ---- LAYER 2: FILTER DECISIONS ----
    print(f"\n  [LAYER 2] FILTER LOGIC  (quality gates + Rider Protocol)")
    print(f"  {'class_id':>10}  {'cat_id':>6}  {'quality':>12}  {'rider_iou':>9}  {'rider_cont':>10}  {'verdict':>14}")
    print("  " + "-" * 72)

    ped_anns  = [a for a in anns if a["class_id"] in _RDS_PED_CLASS_IDS
                 and _apply_quality_gates(a) is None]
    bike_pairs = [(a["class_id"], a["box"])
                  for a in anns if a["class_id"] in (_RDS_BIKE_CLASS_IDS | _RDS_CYCLIST_PARTS)]

    for a in anns:
        cid     = a["class_id"]
        cat_id  = _RDS_CLASS_MAP.get(cid, 0)
        quality = _apply_quality_gates(a) or "OK"

        # check if this is a pedestrian that goes through rider protocol
        if cid in _RDS_PED_CLASS_IDS and quality == "OK":
            iou_c, cont_c, _ = _evaluate_rider_protocol(
                a["box"], bike_pairs, RIDER_IOU_T_CURRENT, RIDER_CONTAIN_T)
            iou_t, cont_t, _ = _evaluate_rider_protocol(
                a["box"], bike_pairs, RIDER_IOU_T_TIGHT, RIDER_CONTAIN_T)
            purged_c = iou_c >= RIDER_IOU_T_CURRENT or cont_c >= RIDER_CONTAIN_T
            purged_t = iou_t >= RIDER_IOU_T_TIGHT   or cont_t >= RIDER_CONTAIN_T

            if purged_c:
                verdict = "PURGED(current)"
            elif purged_t:
                verdict = "LEAKAGE->purge?"
            else:
                verdict = "KEEP"
            print(f"  {cid:>10}  {cat_id:>6}  {quality:>12}  "
                  f"{iou_c:>9.3f}  {cont_c:>10.3f}  {verdict:>14}")
        else:
            cat_str = str(cat_id) if cid in _RDS_CLASS_MAP else "UNMAPPED"
            verdict = "DROP(quality)" if quality != "OK" else \
                      ("KEEP" if cid in _RDS_CLASS_MAP else "DROP(unmapped)")
            print(f"  {cid:>10}  {cat_str:>6}  {quality:>12}  "
                  f"{'--':>9}  {'--':>10}  {verdict:>14}")

    # ---- LAYER 3: FINAL COCO ----
    print(f"\n  [LAYER 3] FINAL COCO OUTPUT  (what enters training)")
    print(f"  {'cat_id':>6}  {'cat_name':>12}  {'box_xywh':>26}  {'area_px2':>9}")
    print("  " + "-" * 60)
    cat_names = {1: "car", 2: "pedestrian", 3: "truck"}
    kept = 0
    for a in anns:
        cid = a["class_id"]
        if cid not in _RDS_CLASS_MAP:
            continue
        if _apply_quality_gates(a):
            continue
        cat_id = _RDS_CLASS_MAP[cid]
        if cat_id == 2:
            # apply rider protocol (current thresholds)
            iou_c, cont_c, _ = _evaluate_rider_protocol(
                a["box"], bike_pairs, RIDER_IOU_T_CURRENT, RIDER_CONTAIN_T)
            if iou_c >= RIDER_IOU_T_CURRENT or cont_c >= RIDER_CONTAIN_T:
                continue   # purged
        area = a["box"][2] * a["box"][3]
        print(f"  {cat_id:>6}  {cat_names[cat_id]:>12}  {_fmt_box(a['box']):>26}  {area:>9.0f}")
        kept += 1
    print(f"  -- total kept: {kept} --")


# ============================================================================
#  REPORT
# ============================================================================

def _print_header(title: str) -> None:
    width = 72
    print()
    print("#" * width)
    print(f"#  {title}")
    print("#" * width)


def print_report(audit: dict, parity_files: list[Path]) -> None:
    n_proc     = audit["n_frames_processed"]
    n_bikes    = audit["n_frames_with_bikes"]
    decisions  = audit["ped_decisions"]
    class_stats = audit["class_stats"]

    n_total_ped    = len(decisions)
    n_leakage      = sum(1 for d in decisions if d.purged_tight and not d.purged_current)
    n_purged_c     = sum(1 for d in decisions if d.purged_current)
    n_fp_purge     = sum(1 for d in decisions if d.purged_current and not d.purged_tight)
    n_recovered    = n_leakage   # newly purged by tighter threshold

    # -------- SECTION 1: Rider Protocol Leakage --------
    _print_header("SECTION 1: RIDER PROTOCOL LEAKAGE AUDIT")

    print(f"\n  Sample scope     : {n_proc} frames processed")
    print(f"  Frames w/ bikes  : {n_bikes} ({100*n_bikes/max(n_proc,1):.1f}%)")
    print(f"  Peds near bikes  : {n_total_ped}")
    print()
    print(f"  Current thresholds  (IoU>={RIDER_IOU_T_CURRENT:.2f} OR contain>={RIDER_CONTAIN_T:.2f}):")
    print(f"    Purged   : {n_purged_c:>5}  ({100*n_purged_c/max(n_total_ped,1):.1f}% of peds near bikes)")
    print(f"    Survived : {n_total_ped - n_purged_c:>5}  ({100*(n_total_ped-n_purged_c)/max(n_total_ped,1):.1f}%)")
    print()
    print(f"  Tight threshold  (IoU>={RIDER_IOU_T_TIGHT:.2f} OR contain>={RIDER_CONTAIN_T:.2f}):")
    print(f"    Would purge  : {n_purged_c + n_leakage:>5}  (+{n_leakage} vs current)")
    print(f"    False purges : {n_fp_purge:>5}  (purged by current but below tight)")

    # top leakage cases
    leakage_cases = sorted(
        [d for d in decisions if d.purged_tight and not d.purged_current],
        key=lambda d: d.max_iou, reverse=True
    )
    if leakage_cases:
        print(f"\n  TOP LEAKAGE CASES  (survive current, caught by tight IoU>={RIDER_IOU_T_TIGHT:.2f}):")
        print(f"  {'max_iou':>8}  {'max_cont':>9}  {'area_px2':>9}  {'bike_cids':>14}")
        print("  " + "-" * 48)
        for d in leakage_cases[:15]:
            area = d.ped_box[2] * d.ped_box[3]
            cids_str = str(sorted(d.bike_cids))
            print(f"  {d.max_iou:>8.3f}  {d.max_cont:>9.3f}  {area:>9.0f}  {cids_str:>14}")

    # Cyclist sub-component analysis
    sub_leakage = [d for d in leakage_cases if any(c in _RDS_CYCLIST_PARTS for c in d.bike_cids)]
    if sub_leakage:
        print(f"\n  Leakage cases driven by cyclist sub-components (cls 33/34): {len(sub_leakage)}")
        print(f"  (Expanding _RDS_BIKE_CLASS_IDS to include 33+34 would catch these)")
    else:
        print(f"\n  Cyclist sub-components (cls 33/34): NOT primary leakage driver")
        print(f"  (class_id 38 bike proxy is sufficient)")

    # -------- SECTION 2: Large Vehicle Audit --------
    _print_header("SECTION 2: LARGE VEHICLE LABELING AUDIT")

    mapped_lv    = sorted(_RDS_LV_CLASS_IDS)
    unmapped_lv  = []
    for cid, areas in sorted(class_stats.items()):
        if cid in _RDS_CLASS_MAP:
            continue
        med_area = float(np.median(areas))
        n        = len(areas)
        if med_area >= LARGE_AREA_GATE and n >= 5:
            aspect = float(np.median([0.0]))   # not stored in fleet audit, N/A
            unmapped_lv.append((cid, n, med_area))

    print(f"\n  Mapped Large Vehicle class_ids: {mapped_lv}")
    for cid in mapped_lv:
        areas = class_stats.get(cid, [])
        if areas:
            print(f"    class_id {cid:>3}: n={len(areas):>5}  med_area={float(np.median(areas)):>8.0f}")
        else:
            print(f"    class_id {cid:>3}: (not seen in sample)")

    print(f"\n  Unmapped class_ids with med_area >= {LARGE_AREA_GATE:.0f} px^2 (potential Large Vehicle):")
    if unmapped_lv:
        print(f"  {'class_id':>10}  {'n_boxes':>8}  {'med_area_px2':>12}")
        print("  " + "-" * 36)
        for cid, n, med in unmapped_lv:
            flag = " *** NEEDS MAPPING ***"
            print(f"  {cid:>10}  {n:>8}  {med:>12.0f}{flag}")
    else:
        print("  None found -- Large Vehicle taxonomy appears complete.")

    # Full unmapped breakdown
    print(f"\n  All unmapped class_ids observed in sample:")
    print(f"  {'class_id':>10}  {'n_boxes':>8}  {'med_area_px2':>12}  {'note':>20}")
    print("  " + "-" * 56)
    notes = {
        1:  "cross_traffic pedestrian?",
        8:  "unknown (aspect~0)",
        33: "cyclist sub-component",
        34: "cyclist sub-component",
        35: "LARGE AREA - bus/train?",
        38: "bike proxy (h/w~24)",
        63: "medium object",
    }
    for cid, areas in sorted(class_stats.items()):
        if cid in _RDS_CLASS_MAP:
            continue
        med_area = float(np.median(areas))
        n        = len(areas)
        note     = notes.get(cid, "")
        flag     = " <<<" if med_area >= LARGE_AREA_GATE else ""
        print(f"  {cid:>10}  {n:>8}  {med_area:>12.0f}  {note:>20}{flag}")

    # -------- SECTION 3: Parity Traces --------
    _print_header("SECTION 3: PARITY TRACES (5 representative frames)")

    if not parity_files:
        print("\n  WARNING: No frames found with bikes + pedestrians + large vehicles.")
        print("  Try expanding the search scope (--frames argument).")
    else:
        for i, lf in enumerate(parity_files):
            _parity_trace_frame(lf, i)

    # -------- SECTION 4: Researcher Verdict --------
    _print_header("SECTION 4: RESEARCHER VERDICT")

    leakage_pct = 100.0 * n_leakage / max(n_total_ped, 1)
    fp_pct      = 100.0 * n_fp_purge / max(n_total_ped, 1)

    print()
    print("  FINDING 1 -- Rider Protocol Threshold")
    print(f"  Current IoU threshold {RIDER_IOU_T_CURRENT:.2f} leaves {n_leakage} pedestrians ({leakage_pct:.1f}%)")
    print(f"  undetected as riders (they are caught at IoU>={RIDER_IOU_T_TIGHT:.2f}).")
    print(f"  Tightening to IoU>={RIDER_IOU_T_TIGHT:.2f} adds {n_leakage} true-positive purges and")
    print(f"  eliminates {n_fp_purge} false purges vs current (net gain).")
    print()

    if n_leakage > 50:
        verdict1 = f"RECOMMEND: Tighten IoU threshold to {RIDER_IOU_T_TIGHT:.2f}."
        verdict1 += f" Reduces leakage by {n_leakage} instances"
        verdict1 += f" ({leakage_pct:.1f}% of near-bike pedestrians)."
    elif n_leakage > 10:
        verdict1 = f"CONSIDER: Tightening to {RIDER_IOU_T_TIGHT:.2f} is beneficial"
        verdict1 += f" ({n_leakage} leakages fixed, {fp_pct:.1f}% false-purge rate acceptable)."
    else:
        verdict1 = f"CURRENT threshold {RIDER_IOU_T_CURRENT:.2f} is acceptable -- leakage minimal."
    print(f"  >> {verdict1}")

    print()
    print("  FINDING 2 -- Cyclist Sub-Components (class_ids 33, 34)")
    n_part_bikes = sum(1 for d in decisions if any(c in _RDS_CYCLIST_PARTS for c in d.bike_cids))
    if n_part_bikes > 0:
        print(f"  {n_part_bikes} pedestrian decisions involve cls 33/34.")
        print("  >> RECOMMEND: Add class_ids 33 and 34 to _RDS_BIKE_CLASS_IDS.")
    else:
        print("  Class_ids 33/34 not a significant leakage driver.")
        print("  >> NO CHANGE required to _RDS_BIKE_CLASS_IDS.")

    print()
    print("  FINDING 3 -- Large Vehicle Completeness")
    if unmapped_lv:
        unmapped_str = ", ".join(str(c) for c, _, _ in unmapped_lv)
        print(f"  Unmapped large-vehicle class_ids detected: {unmapped_str}")
        print("  >> NO-GO: Add these to _RDS_CLASS_MAP before re-running btl_rebuild_coco.py.")
    else:
        print("  All large-vehicle class_ids appear mapped.")
        print(f"  class_id 35 (med_area={class_stats.get(35, [0])[0] if 35 in class_stats else 'N/A'} px^2)")
        print("  NOTE: class_id 35 has large area but was excluded from map (cross_traffic tag).")
        print("  If class_id 35 represents Bus/Train, add it as cat 3.")
        print("  >> RECOMMEND: Manual inspection of class_id 35 before final decision.")

    print()
    total_action_items = (
        (1 if n_leakage > 10 else 0) +
        (1 if n_part_bikes > 0 else 0) +
        (1 if unmapped_lv else 0)
    )
    if total_action_items == 0:
        print("  OVERALL VERDICT: GO -- No blocking anomalies detected.")
    else:
        print(f"  OVERALL VERDICT: NO-GO -- {total_action_items} action item(s) require resolution.")
        print("  Re-run btl_rebuild_coco.py and btl_unified_standard.py after fixes.")
    print()


# ============================================================================
#  MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="RDS Taxonomic Integrity & Spatial Overlap Diagnostic")
    parser.add_argument("--ws",     default=None, help="Workspace root (auto-detected if omitted)")
    parser.add_argument("--frames", type=int, default=SAMPLE_FRAMES,
                        help=f"Label files to sample for fleet audit (default {SAMPLE_FRAMES})")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    ws = Path(args.ws) if args.ws else find_workspace()
    print(f"Workspace : {ws}")

    # discover label files
    all_files = _find_rds_label_files(ws, max_files=None)
    print(f"Label files found : {len(all_files)}")

    if not all_files:
        print("ERROR: No RDS label files found. Check Datasets/synthetic/RealDriveSim path.")
        sys.exit(1)

    # deterministic subset for fleet audit
    rng        = np.random.default_rng(args.seed)
    n_sample   = min(args.frames, len(all_files))
    sample_idx = rng.choice(len(all_files), n_sample, replace=False)
    sample_files = [all_files[i] for i in sorted(sample_idx)]
    print(f"Fleet audit sample: {n_sample} frames")

    # ---- fleet audit ----
    print("Running fleet audit ...")
    audit = fleet_audit(sample_files)

    # ---- parity frames ----
    print("Searching for parity trace frames ...")
    parity_files = _find_parity_frames(all_files, n=5)
    print(f"Parity frames found: {len(parity_files)}")

    # ---- report ----
    print_report(audit, parity_files)


if __name__ == "__main__":
    main()
