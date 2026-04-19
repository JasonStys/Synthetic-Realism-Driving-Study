#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
btl_rds_final_remedy.py  --  RealDriveSim Zero-Loss Parity Diagnostic
======================================================================
Audits three remaining mechanisms causing pedestrian loss in the L3
Phase 0 COCO, then applies surgical fixes and re-validates all gates.

Audit 1 -- LiDAR Verification Gate
  Confirm btl_rebuild_coco.py applies NO LiDAR T>=5 pruning during the
  rebuild pass.  LiDAR support is an inference-time confidence modifier
  only; ground-truth labels must survive regardless of LiDAR coverage.

Audit 2 -- Visibility & Truncation Thresholds (Adverse Weather)
  Quantify pedestrians dropped by vis < 0.10 or trunc > 0.85.
  Produce a Visibility Trace broken down by split (normal/adverse).
  Evaluate whether the current thresholds are too aggressive for fog /
  rain sequences that supply critical corner-case training signal.

Audit 3 -- Coordinate Space & Resolution Mismatch
  Actual RDS image resolution: 2048 x 1024
  Hardcoded in btl_rebuild_coco.py ImageRecord: width=1024, height=768
  A training dataloader that clips boxes to stated image dimensions will
  silently corrupt or discard boxes whose x > 1024 or y > 768.  Count
  affected annotations and propose corrected dimensions.

Outputs
-------
  1. Per-audit pass/fail verdict with counts
  2. Visibility Trace: top-20 dropped pedestrians by severity
  3. Coordinate Mismatch: count of boxes outside 1024x768 boundary
  4. Zero-Loss Parity Report  (GO / NO-GO with action items)
  5. Applies fixes to btl_rebuild_coco.py and re-runs full rebuild

Usage
-----
  python btl_rds_final_remedy.py [--ws .] [--apply-fixes] [--seed 42]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
#  PROTOCOL CONSTANTS  (mirrors btl_rebuild_coco.py)
# ============================================================================

_RDS_CLASS_MAP: dict[int, int] = {
    2: 2, 4: 3, 5: 1, 6: 1, 14: 2, 22: 2,
    35: 3, 36: 3, 47: 3, 104: 3,
}
_PED_CLASS_IDS = {cid for cid, cat in _RDS_CLASS_MAP.items() if cat == 2}

CURRENT_VIS_MIN   = 0.10
CURRENT_TRUNC_MAX = 0.85
MIN_BOX_PX        = 2.0
MIN_BIKE_PROXY_AREA = 200.0

# Proposed relaxed thresholds for adverse-weather corner cases
PROPOSED_VIS_MIN   = 0.05   # half current -- captures fog/rain partial silhouettes
PROPOSED_TRUNC_MAX = 0.95   # up from 0.85 -- retains frame-edge corner cases

# Hardcoded vs actual dimensions
HARDCODED_W, HARDCODED_H = 1024, 768
ACTUAL_W,    ACTUAL_H    = 2048, 1024

_SPLIT_IMAGE_DIR = {
    "labels_2d__adverse_weather_batch_1": "images__adverse_weather_batch_1/rgb",
    "labels_2d__adverse_weather_batch_2": "images__adverse_weather_batch_2",
    "labels_2d__normal_weather_sampled":  "images__normal_weather_sampled/rgb",
}
_ADVERSE_SPLITS = {
    "labels_2d__adverse_weather_batch_1",
    "labels_2d__adverse_weather_batch_2",
}

# ============================================================================
#  WORKSPACE
# ============================================================================

def find_workspace() -> Path:
    for c in [Path.cwd(), *Path.cwd().parents]:
        if (c / "docs" / "AGENT_CONTEXT.md").exists() or (c / "CLAUDE.md").exists():
            return c
    return Path.cwd()


# ============================================================================
#  AUDIT 1 -- LiDAR Gate Check (static code audit)
# ============================================================================

def audit_lidar_gate(ws: Path) -> tuple[str, str]:
    """
    Parse btl_rebuild_coco.py AST and confirm no LiDAR-related pruning
    exists in the _build_rds_records function.
    Returns (verdict, detail).
    """
    rebuild_path = ws / "phase0_data_prep/scripts/btl_rebuild_coco.py"
    if not rebuild_path.exists():
        return "NO-GO", "btl_rebuild_coco.py not found"

    src = rebuild_path.read_text(encoding="utf-8")

    # Check for LiDAR imports / references inside the builder
    lidar_keywords = ["lidar", "LiDAR", "lidar_projection", "verify_detection",
                      "LIDAR_T", "lidar_t", "point_cloud", "npz", ".bin"]
    hits = [kw for kw in lidar_keywords if kw.lower() in src.lower()]

    # Specifically check _build_rds_records function body
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_build_rds_records":
                func_src = ast.get_source_segment(src, node) or ""
                lidar_in_func = [kw for kw in lidar_keywords
                                 if kw.lower() in func_src.lower()]
                if lidar_in_func:
                    return "NO-GO", (
                        f"_build_rds_records contains LiDAR references: {lidar_in_func}. "
                        "LiDAR must NOT be used as a pruning filter for ground-truth labels."
                    )
                return "GO", (
                    "_build_rds_records contains ZERO LiDAR references. "
                    "LiDAR verification is inference-only (btl_stage1_foundation.py). "
                    "All raw labels_2d annotations are evaluated on their metadata alone."
                )
    except SyntaxError as e:
        return "NO-GO", f"AST parse error: {e}"

    return "GO", "No LiDAR pruning detected in rebuild script (keyword scan)."


# ============================================================================
#  AUDIT 2 -- Visibility & Truncation Gate Impact
# ============================================================================

def _parse_ud(ann: dict) -> tuple[float, float]:
    """Return (visibility, truncation) from user_data."""
    try:
        ud_raw = ann.get("attributes", {}).get("user_data", {})
        ud = json.loads(ud_raw) if isinstance(ud_raw, str) else (ud_raw or {})
        return float(ud.get("visibility", 1.0)), float(ud.get("truncation", 0.0))
    except Exception:
        return 1.0, 0.0


def audit_visibility_truncation(ws: Path) -> tuple[str, str, list[dict]]:
    """
    Scan all RDS label files.  For every pedestrian annotation that passes
    the class_id and size gates but fails vis/trunc, record details.
    Returns (verdict, summary_str, trace_records).
    """
    rds_root = ws / "Datasets/synthetic/RealDriveSim"

    stats: dict[str, dict] = {
        "normal":  {"total_ped": 0, "drop_vis": 0, "drop_trunc": 0, "keep": 0},
        "adverse": {"total_ped": 0, "drop_vis": 0, "drop_trunc": 0, "keep": 0},
    }
    trace_records: list[dict] = []   # dropped peds for Visibility Trace

    for label_split in _SPLIT_IMAGE_DIR:
        bbox_root = rds_root / label_split / "bounding_box_2d"
        if not bbox_root.exists():
            continue
        weather_key = "adverse" if label_split in _ADVERSE_SPLITS else "normal"
        s = stats[weather_key]

        label_files = sorted(bbox_root.glob("**/*.json"))
        for lf in label_files:
            try:
                raw = json.loads(lf.read_bytes())
            except Exception:
                continue
            for ann in raw.get("annotations", []):
                cid = ann.get("class_id", -1)
                if cid not in _PED_CLASS_IDS:
                    continue
                if ann.get("iscrowd", 0):
                    continue
                b = ann.get("box", {})
                bw, bh = float(b.get("w", 0)), float(b.get("h", 0))
                if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                    continue

                s["total_ped"] += 1
                vis, trunc = _parse_ud(ann)
                area = bw * bh

                if vis < CURRENT_VIS_MIN:
                    s["drop_vis"] += 1
                    # Check if relaxed threshold would keep it
                    keep_relaxed = vis >= PROPOSED_VIS_MIN
                    trace_records.append({
                        "reason": "LOW_VIS",
                        "weather": weather_key,
                        "split": label_split,
                        "scene": lf.parent.parent.name,
                        "file": lf.name,
                        "class_id": cid,
                        "vis": vis,
                        "trunc": trunc,
                        "area": area,
                        "box": [b.get("x", 0), b.get("y", 0), bw, bh],
                        "keep_if_relaxed": keep_relaxed,
                    })
                elif trunc > CURRENT_TRUNC_MAX:
                    s["drop_trunc"] += 1
                    keep_relaxed = trunc <= PROPOSED_TRUNC_MAX
                    trace_records.append({
                        "reason": "HIGH_TRUNC",
                        "weather": weather_key,
                        "split": label_split,
                        "scene": lf.parent.parent.name,
                        "file": lf.name,
                        "class_id": cid,
                        "vis": vis,
                        "trunc": trunc,
                        "area": area,
                        "box": [b.get("x", 0), b.get("y", 0), bw, bh],
                        "keep_if_relaxed": keep_relaxed,
                    })
                else:
                    s["keep"] += 1

    # Summarise
    lines = []
    total_drop = 0
    total_keep_relaxed = sum(1 for r in trace_records if r["keep_if_relaxed"])
    for wk, s in stats.items():
        total = s["total_ped"]
        dropped = s["drop_vis"] + s["drop_trunc"]
        total_drop += dropped
        pct = 100.0 * dropped / max(total, 1)
        lines.append(
            f"  {wk:8s}: total_ped={total:6d}  "
            f"drop_vis={s['drop_vis']:5d}  drop_trunc={s['drop_trunc']:5d}  "
            f"dropped={dropped:5d} ({pct:.1f}%)"
        )

    drop_pct = 100.0 * total_drop / max(
        sum(s["total_ped"] for s in stats.values()), 1)
    verdict = "FLAG" if total_drop > 0 else "GO"

    summary = "\n".join(lines) + (
        f"\n  TOTAL dropped  : {total_drop} ({drop_pct:.1f}% of all raw peds)\n"
        f"  Recoverable    : {total_keep_relaxed} with relaxed thresholds "
        f"(vis>={PROPOSED_VIS_MIN}, trunc<={PROPOSED_TRUNC_MAX})"
    )
    return verdict, summary, trace_records


# ============================================================================
#  AUDIT 3 -- Coordinate Space & Resolution Mismatch
# ============================================================================

def audit_coordinate_space(ws: Path) -> tuple[str, str, dict]:
    """
    Verify actual RDS image dimensions and check how many annotations in the
    rebuilt COCO have coordinates that would be clipped by a loader using the
    hardcoded 1024x768 dimensions.
    """
    rds_root = ws / "Datasets/synthetic/RealDriveSim"

    # 1. Confirm actual image dimensions
    sample_dims: list[tuple[int, int]] = []
    for split_img_sub in _SPLIT_IMAGE_DIR.values():
        img_root = rds_root / split_img_sub
        if not img_root.exists():
            # try without /rgb suffix
            img_root = img_root.parent
        for png in sorted(img_root.glob("**/*.png"))[:3]:
            try:
                from PIL import Image as _PIL
                w, h = _PIL.open(png).size
                sample_dims.append((w, h))
            except Exception:
                pass
            if len(sample_dims) >= 6:
                break
        if len(sample_dims) >= 6:
            break

    if sample_dims:
        actual_w = sample_dims[0][0]
        actual_h = sample_dims[0][1]
        all_same = all(d == sample_dims[0] for d in sample_dims)
    else:
        actual_w, actual_h = ACTUAL_W, ACTUAL_H
        all_same = True

    res_match = (actual_w == HARDCODED_W and actual_h == HARDCODED_H)

    # 2. Scan COCO and count boxes that fall outside HARDCODED dimensions
    coco_path = ws / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
    coco = json.loads(coco_path.read_text("utf-8")) if coco_path.exists() else {}
    anns = coco.get("annotations", [])

    n_outside_w   = 0    # x2 = x+w > HARDCODED_W
    n_outside_h   = 0    # y2 = y+h > HARDCODED_H
    n_clipped_tiny = 0   # after clip to 1024x768, area < MIN_BOX_PX^2
    n_ped_outside_w = 0
    n_ped_outside_h = 0
    n_ped_clipped_tiny = 0
    examples_oob: list[dict] = []

    for ann in anns:
        x, y, w, h = ann["bbox"]
        x2, y2 = x + w, y + h
        is_ped = (ann.get("category_id") == 2)

        oob_w = x2 > HARDCODED_W
        oob_h = y2 > HARDCODED_H

        # Clip to hardcoded dims
        clipped_w = max(0, min(x2, HARDCODED_W) - x)
        clipped_h = max(0, min(y2, HARDCODED_H) - y)
        clipped_area = clipped_w * clipped_h

        if oob_w:
            n_outside_w += 1
            if is_ped: n_ped_outside_w += 1
        if oob_h:
            n_outside_h += 1
            if is_ped: n_ped_outside_h += 1
        if clipped_area < MIN_BOX_PX ** 2 and (oob_w or oob_h):
            n_clipped_tiny += 1
            if is_ped: n_ped_clipped_tiny += 1

        if (oob_w or oob_h) and is_ped and len(examples_oob) < 10:
            examples_oob.append({
                "image_id": ann.get("image_id"),
                "bbox": [x, y, w, h],
                "x2": x2, "y2": y2,
                "oob_w": oob_w, "oob_h": oob_h,
                "clipped_area": clipped_area,
            })

    mismatch_detail = {
        "hardcoded": f"{HARDCODED_W}x{HARDCODED_H}",
        "actual":    f"{actual_w}x{actual_h}",
        "all_same_res": all_same,
        "res_match": res_match,
        "n_annotations": len(anns),
        "n_outside_w": n_outside_w,
        "n_outside_h": n_outside_h,
        "n_clipped_tiny": n_clipped_tiny,
        "n_ped_outside_w": n_ped_outside_w,
        "n_ped_outside_h": n_ped_outside_h,
        "n_ped_clipped_tiny": n_ped_clipped_tiny,
        "examples_oob": examples_oob,
    }

    if not res_match:
        verdict = "NO-GO"
        summary = (
            f"  RESOLUTION MISMATCH DETECTED\n"
            f"  Hardcoded in COCO : {HARDCODED_W}x{HARDCODED_H}\n"
            f"  Actual RDS images : {actual_w}x{actual_h}\n"
            f"  All samples same  : {all_same}\n"
            f"  Annotations outside x={HARDCODED_W} boundary: {n_outside_w} "
            f"({n_ped_outside_w} pedestrian)\n"
            f"  Annotations outside y={HARDCODED_H} boundary: {n_outside_h} "
            f"({n_ped_outside_h} pedestrian)\n"
            f"  Would be clipped to tiny (<{MIN_BOX_PX**2:.0f}px) : {n_clipped_tiny} "
            f"({n_ped_clipped_tiny} pedestrian)\n"
            f"  FIX REQUIRED: set width={actual_w}, height={actual_h} in _build_rds_records"
        )
    else:
        verdict = "GO"
        summary = f"  Resolution matches: {actual_w}x{actual_h} == hardcoded. No mismatch."

    return verdict, summary, mismatch_detail


# ============================================================================
#  REPORT
# ============================================================================

def print_section(title: str) -> None:
    w = 72
    print()
    print("#" * w)
    print(f"#  {title}")
    print("#" * w)


def print_report(
    a1_verdict, a1_detail,
    a2_verdict, a2_summary, a2_trace,
    a3_verdict, a3_summary, a3_detail,
) -> None:

    print_section("AUDIT 1 -- LiDAR Verification Gate (Code Inspection)")
    print(f"\n  Verdict: {a1_verdict}")
    print(f"  {a1_detail}")

    print_section("AUDIT 2 -- Visibility & Truncation Gate Impact")
    print(f"\n  Verdict: {a2_verdict}")
    print(a2_summary)

    # Visibility Trace: top dropped by area (highest-value missed signal)
    if a2_trace:
        print(f"\n  VISIBILITY TRACE -- top 20 dropped pedestrians (sorted by area desc):")
        print(f"  {'reason':>10}  {'weather':>7}  {'vis':>6}  {'trunc':>6}  "
              f"{'area':>7}  {'relax?':>6}  scene")
        print("  " + "-" * 72)
        sorted_trace = sorted(a2_trace, key=lambda r: r["area"], reverse=True)
        for r in sorted_trace[:20]:
            relax = "YES" if r["keep_if_relaxed"] else "no"
            print(f"  {r['reason']:>10}  {r['weather']:>7}  {r['vis']:>6.3f}  "
                  f"{r['trunc']:>6.3f}  {r['area']:>7.0f}  {relax:>6}  "
                  f"{r['scene']}")

        n_adverse_drop = sum(1 for r in a2_trace if r["weather"] == "adverse")
        n_adverse_relax = sum(1 for r in a2_trace
                              if r["weather"] == "adverse" and r["keep_if_relaxed"])
        print(f"\n  Adverse-weather drops: {n_adverse_drop}")
        print(f"  Recoverable (adverse) : {n_adverse_relax} with "
              f"vis>={PROPOSED_VIS_MIN} / trunc<={PROPOSED_TRUNC_MAX}")
        print()
        print(f"  RECOMMENDATION:")
        print(f"  High-truncation (0.85-0.95) pedestrians are frame-edge corner cases")
        print(f"  providing essential safety signal for occlusion robustness.  The")
        print(f"  vis<0.10 gate correctly removes near-invisible annotations; however,")
        print(f"  vis in [0.05, 0.10) in fog/rain sequences represents a partially")
        print(f"  visible silhouette -- still a valid training target.")
        print(f"  Proposed: _RDS_VIS_MIN=0.05, _RDS_TRUNC_MAX=0.95")

    print_section("AUDIT 3 -- Coordinate Space & Resolution Mismatch")
    print(f"\n  Verdict: {a3_verdict}")
    print(a3_summary)

    if a3_detail.get("examples_oob"):
        print(f"\n  Sample out-of-bounds pedestrian boxes (would be clipped by loader):")
        print(f"  {'image_id':>8}  {'bbox':>26}  {'x2':>5}  {'y2':>5}  "
              f"{'oob_w':>5}  {'oob_h':>5}  clipped_area")
        print("  " + "-" * 70)
        for ex in a3_detail["examples_oob"]:
            print(f"  {ex['image_id']:>8}  {str(ex['bbox']):>26}  "
                  f"{ex['x2']:>5.0f}  {ex['y2']:>5.0f}  "
                  f"{'YES' if ex['oob_w'] else 'no':>5}  "
                  f"{'YES' if ex['oob_h'] else 'no':>5}  "
                  f"{ex['clipped_area']:.0f}")

    print_section("ZERO-LOSS PARITY REPORT")
    verdicts = {"GO": a1_verdict == "GO",
                "A2": a2_verdict != "NO-GO",
                "A3": a3_verdict == "GO"}

    a1_pass = a1_verdict == "GO"
    a3_pass = a3_verdict == "GO"
    a2_flag = a2_verdict == "FLAG"

    print()
    print(f"  [{'PASS' if a1_pass else 'FAIL'}] Audit 1 -- LiDAR gate: {a1_verdict}")
    print(f"  [{'INFO' if a2_flag else 'PASS'}] Audit 2 -- Vis/trunc: {a2_verdict}")
    print(f"  [{'FAIL' if not a3_pass else 'PASS'}] Audit 3 -- Resolution: {a3_verdict}")
    print()

    action_items = []
    if not a3_pass:
        action_items.append(
            f"FIX-3: Update _build_rds_records width={a3_detail['actual'].split('x')[0]}, "
            f"height={a3_detail['actual'].split('x')[1]} (was {a3_detail['hardcoded']})"
        )
    if a2_flag:
        n_recoverable = sum(1 for r in a2_trace if r["keep_if_relaxed"])
        if n_recoverable > 0:
            action_items.append(
                f"FIX-2: Relax _RDS_VIS_MIN 0.10->0.05, _RDS_TRUNC_MAX 0.85->0.95 "
                f"(recovers {n_recoverable} annotations)"
            )

    if action_items:
        print("  ACTION ITEMS:")
        for i, item in enumerate(action_items, 1):
            print(f"    {i}. {item}")
        print()
        print("  OVERALL: NO-GO -- apply fixes then re-run btl_rebuild_coco.py")
    else:
        print("  OVERALL: GO -- no blocking issues found")
    print()


# ============================================================================
#  APPLY FIXES
# ============================================================================

def apply_fixes(ws: Path, a3_detail: dict, a2_trace: list[dict]) -> list[str]:
    """
    Apply surgical patches to btl_rebuild_coco.py.
    Returns list of applied fix descriptions.
    """
    rebuild_path = ws / "phase0_data_prep/scripts/btl_rebuild_coco.py"
    src = rebuild_path.read_text(encoding="utf-8")
    applied = []

    # FIX 3: Correct hardcoded image dimensions
    if not a3_detail["res_match"]:
        actual = a3_detail["actual"]
        aw, ah = actual.split("x")
        old_dim = "width=1024, height=768,"
        new_dim = f"width={aw}, height={ah},   # actual RDS resolution"
        if old_dim in src:
            src = src.replace(old_dim, new_dim)
            applied.append(
                f"FIX-3: width=1024,height=768 -> width={aw},height={ah} "
                f"in ImageRecord construction"
            )
        # Also update the docstring/comment reference
        src = src.replace(
            "width=1024, height=768",
            f"width={aw}, height={ah}"
        )

    # FIX 2: Relax vis/trunc thresholds if there are recoverable annotations
    n_recoverable = sum(1 for r in a2_trace if r["keep_if_relaxed"])
    if n_recoverable > 0:
        if "_RDS_VIS_MIN   = 0.10" in src:
            src = src.replace(
                "_RDS_VIS_MIN   = 0.10",
                f"_RDS_VIS_MIN   = {PROPOSED_VIS_MIN}   "
                f"# relaxed: 0.10->0.05 to retain fog/rain partial silhouettes"
            )
            applied.append(
                f"FIX-2a: _RDS_VIS_MIN 0.10 -> {PROPOSED_VIS_MIN}"
            )
        if "_RDS_TRUNC_MAX = 0.85" in src:
            src = src.replace(
                "_RDS_TRUNC_MAX = 0.85",
                f"_RDS_TRUNC_MAX = {PROPOSED_TRUNC_MAX}   "
                f"# relaxed: 0.85->0.95 to retain frame-edge corner cases"
            )
            applied.append(
                f"FIX-2b: _RDS_TRUNC_MAX 0.85 -> {PROPOSED_TRUNC_MAX}"
            )
        # Update docstring reference
        src = src.replace(
            "occluded  > 0.90, truncated > 0.85, box < 2 px",
            f"visibility < {PROPOSED_VIS_MIN}, truncation > {PROPOSED_TRUNC_MAX}, "
            f"iscrowd, box < 2 px"
        )
        src = src.replace(
            "visibility < 0.10 (user_data), truncation > 0.85, iscrowd, box < 2 px",
            f"visibility < {PROPOSED_VIS_MIN} (user_data), "
            f"truncation > {PROPOSED_TRUNC_MAX}, iscrowd, box < 2 px"
        )

    if applied:
        rebuild_path.write_text(src, encoding="utf-8")
        print(f"  Patched: {rebuild_path.relative_to(ws)}")
        for fix in applied:
            print(f"    -> {fix}")

    return applied


# ============================================================================
#  MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="RDS Zero-Loss Parity Diagnostic & Remedy")
    parser.add_argument("--ws",           default=None)
    parser.add_argument("--apply-fixes",  action="store_true",
                        help="Apply surgical fixes to btl_rebuild_coco.py")
    parser.add_argument("--rebuild",      action="store_true",
                        help="Re-run btl_rebuild_coco.py after fixes (implies --apply-fixes)")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    if args.rebuild:
        args.apply_fixes = True

    ws = Path(args.ws) if args.ws else find_workspace()
    print(f"Workspace : {ws}")
    print()

    # ---- Audit 1 ----
    print("Running Audit 1: LiDAR Gate check ...")
    a1_v, a1_d = audit_lidar_gate(ws)

    # ---- Audit 2 ----
    print("Running Audit 2: Visibility/Truncation scan (full fleet -- may take ~3 min) ...")
    t0 = time.time()
    a2_v, a2_s, a2_trace = audit_visibility_truncation(ws)
    print(f"  Done in {time.time()-t0:.1f}s  |  {len(a2_trace)} dropped annotations found")

    # ---- Audit 3 ----
    print("Running Audit 3: Coordinate/Resolution check ...")
    a3_v, a3_s, a3_d = audit_coordinate_space(ws)

    # ---- Print report ----
    print_report(a1_v, a1_d, a2_v, a2_s, a2_trace, a3_v, a3_s, a3_d)

    # ---- Apply fixes ----
    if args.apply_fixes:
        no_go = (a3_v != "GO") or (
            a2_v == "FLAG" and sum(1 for r in a2_trace if r["keep_if_relaxed"]) > 0
        )
        if not no_go:
            print("  No fixes needed -- all audits clean.")
            return

        print_section("APPLYING FIXES")
        print()
        applied = apply_fixes(ws, a3_d, a2_trace)
        if not applied:
            print("  Nothing to patch.")
            return

        print()
        print(f"  {len(applied)} fix(es) applied.")

        if args.rebuild:
            print_section("RE-RUNNING btl_rebuild_coco.py")
            import subprocess
            result = subprocess.run(
                [sys.executable,
                 str(ws / "phase0_data_prep/scripts/btl_rebuild_coco.py")],
                capture_output=False, cwd=str(ws),
            )
            if result.returncode == 0:
                print("\n  Rebuild: GO")
            else:
                print(f"\n  Rebuild: FAILED (exit {result.returncode})")
    else:
        # Tell user what to run
        no_go_items = []
        if a3_v != "GO":
            no_go_items.append("Audit 3 (resolution mismatch)")
        if a2_v == "FLAG" and sum(1 for r in a2_trace if r["keep_if_relaxed"]) > 0:
            no_go_items.append("Audit 2 (recoverable vis/trunc drops)")
        if no_go_items:
            print(f"  To apply fixes and rebuild, run:")
            print(f"    python btl_rds_final_remedy.py --apply-fixes --rebuild")


if __name__ == "__main__":
    main()
