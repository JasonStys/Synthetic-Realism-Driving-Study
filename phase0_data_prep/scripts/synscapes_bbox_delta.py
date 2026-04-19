#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synscapes_bbox_delta.py -- Surgical Bbox-Drop Diagnostic for Synscapes (L1)
===========================================================================

Takes one Synscapes image ID and prints a three-panel comparison:

  Panel 1 -- RAW META   : every instance in meta/{image_id}.json
  Panel 2 -- COCO       : every annotation in the standardised cohort COCO
  Panel 3 -- DELTA      : why each raw instance was dropped (root-cause label)

Root-cause labels
-----------------
  CLASS_EXCLUDED_RIDER      class 25 (Rider) -- Pedestrian Pivot strips riders.
                            _SYN_CLASS_MAP in btl_gt_alignment.py intentionally
                            omits class 25. These are hard-negatives that are
                            completely absent from the COCO, NOT remapped to id=0.
  CLASS_EXCLUDED_BICYCLE    class 33 (Bicycle object) -- same exclusion.
  CLASS_EXCLUDED_MOTORCYCLE class 32 -- same.
  CLASS_EXCLUDED_OTHER      any other unmapped Synscapes class (31=train, etc.)
  TRUNCATED                 truncated > 0.85 threshold (btl_gt_alignment line 326)
  OCCLUDED                  occluded  > 0.90 threshold (btl_gt_alignment line 328)
  TINY_BOX                  width < 2 px or height < 2 px after pixel conversion
  NEGATIVE_EXTENT           xmin < 0 or ymin < 0 (outside frame) -- degenerate bbox
  IMAGE_PRUNED              image was removed by _best_subset JSD balancer (volume
                            or class-balance sampling) or median hard-gate in
                            btl_balance_hf_slice; image not present in final COCO
  IN_COCO                   annotation survived every filter and is in the COCO

Usage
-----
  python phase0_data_prep/scripts/synscapes_bbox_delta.py --image-id 1
  python phase0_data_prep/scripts/synscapes_bbox_delta.py --image-id 4509 --ws /path/to/repo
  python phase0_data_prep/scripts/synscapes_bbox_delta.py --image-id 1 --show-kept

The script auto-discovers the workspace root (looks for docs/AGENT_CONTEXT.md or CLAUDE.md walking upward).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ============================================================================
#  CONSTANTS -- mirror btl_gt_alignment.py exactly
# ============================================================================

# Synscapes Cityscapes class-ID -> BTL index (0=car, 1=ped, 2=truck)
# Class 25 (rider), 32 (motorcycle), 33 (bicycle) are intentionally absent.
_SYN_CLASS_MAP: dict[int, int] = {
    24: 1,   # person  -> pedestrian
    26: 0,   # car     -> car
    27: 2,   # truck   -> truck
    28: 2,   # bus     -> truck (heavy vehicle)
}

# Human-readable Synscapes / Cityscapes class names (partial list)
_SYN_CLASS_NAME: dict[int, str] = {
    24: "person",
    25: "rider",
    26: "car",
    27: "truck",
    28: "bus",
    29: "caravan",
    30: "trailer",
    31: "train",
    32: "motorcycle",
    33: "bicycle",
}

# BTL class index -> COCO category id
_BTL_CAT_ID: dict[int, int] = {0: 1, 1: 2, 2: 3}
_BTL_CAT_NAME: dict[int, str] = {0: "car", 1: "pedestrian", 2: "truck"}

# Visibility/truncation thresholds (btl_gt_alignment.py lines 326-329)
TRUNC_THRESH = 0.85
OCCL_THRESH  = 0.90
MIN_PX       = 2.0   # minimum side-length in pixels

# ============================================================================
#  WORKSPACE DISCOVERY
# ============================================================================

def find_workspace(start: Path | None = None) -> Path:
    """Walk upward until docs/AGENT_CONTEXT.md or CLAUDE.md is found."""
    root = (start or Path.cwd()).resolve()
    for candidate in [root, *root.parents]:
        if (candidate / "docs" / "AGENT_CONTEXT.md").exists() or (candidate / "CLAUDE.md").exists():
            return candidate
    return root


# ============================================================================
#  PATH HELPERS
# ============================================================================

def _meta_path(ws: Path, stem: str) -> Path:
    return ws / "Datasets" / "synthetic" / "Synscapes" / "Synscapes" / "meta" / f"{stem}.json"


def _phase0_coco(ws: Path) -> Path:
    return ws / "Datasets" / "cache" / "btl" / "phase0_final" / "synscapes" / "train_coco.json"


def _intermediate_coco(ws: Path) -> Path:
    """The upstream annotation file, before btl_gt_alignment and balancing."""
    candidates = [
        ws / "Datasets" / "cache" / "synscapes_train_coco.json",
        ws / "Datasets" / "cache" / "data" / "synscapes" / "annotations" / "train_coco.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]  # return preferred path even if missing


# ============================================================================
#  LOAD HELPERS
# ============================================================================

def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_coco_index(coco_path: Path) -> tuple[dict[str, dict], dict[int, list[dict]]]:
    """
    Returns:
        stem_to_img  : {file_stem -> image_record}
        ann_by_img   : {image_id -> [annotation, ...]}
    """
    coco = load_json(coco_path)
    stem_to_img: dict[str, dict] = {}
    for img in coco.get("images", []):
        stem = Path(img.get("file_name", "")).stem
        stem_to_img[stem] = img

    ann_by_img: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        iid = ann["image_id"]
        ann_by_img.setdefault(iid, []).append(ann)

    return stem_to_img, ann_by_img


# ============================================================================
#  DELTA CLASSIFIER
#   For each raw meta instance, decide whether it passed every filter or
#   explain exactly which gate rejected it.
# ============================================================================

def classify_instance(
    iid: str,
    cls: int,
    b: dict,
    trunc_val: float,
    occl_val: float,
    W: float,
    H: float,
) -> tuple[str, str, dict]:
    """
    Returns (status_code, human_reason, pixel_bbox).

    pixel_bbox = {"xmin", "ymin", "xmax", "ymax", "w_px", "h_px", "area_px2"}
    or empty dict if the box cannot be computed.
    """
    # Convert normalised bbox to pixels
    xmin_n = float(b.get("xmin", 0.0))
    xmax_n = float(b.get("xmax", 0.0))
    ymin_n = float(b.get("ymin", 0.0))
    ymax_n = float(b.get("ymax", 0.0))

    xmin_px = xmin_n * W
    xmax_px = xmax_n * W
    ymin_px = ymin_n * H
    ymax_px = ymax_n * H
    w_px    = xmax_px - xmin_px
    h_px    = ymax_px - ymin_px

    bbox = {
        "xmin_n": round(xmin_n, 5), "xmax_n": round(xmax_n, 5),
        "ymin_n": round(ymin_n, 5), "ymax_n": round(ymax_n, 5),
        "xmin_px": round(xmin_px, 1), "xmax_px": round(xmax_px, 1),
        "ymin_px": round(ymin_px, 1), "ymax_px": round(ymax_px, 1),
        "w_px": round(w_px, 1),  "h_px": round(h_px, 1),
        "area_px2": round(w_px * h_px, 1),
    }

    # Gate 1 -- class exclusion (checked first, before anything else)
    if cls == 25:
        return (
            "CLASS_EXCLUDED_RIDER",
            f"class 25 (rider) is intentionally absent from _SYN_CLASS_MAP. "
            f"Pedestrian Pivot protocol strips cyclists/motorcyclists as hard-negatives. "
            f"They are DROPPED entirely -- not remapped to background id=0.",
            bbox,
        )
    if cls == 33:
        return (
            "CLASS_EXCLUDED_BICYCLE",
            f"class 33 (bicycle object) -- not in _SYN_CLASS_MAP. "
            f"Standalone bicycle assets are excluded; only riders on bicycles could "
            f"appear as class 25, which is also excluded.",
            bbox,
        )
    if cls == 32:
        return (
            "CLASS_EXCLUDED_MOTORCYCLE",
            f"class 32 (motorcycle) -- not in _SYN_CLASS_MAP. Excluded per BTL VRU protocol.",
            bbox,
        )
    if cls not in _SYN_CLASS_MAP:
        cname = _SYN_CLASS_NAME.get(cls, f"unknown_{cls}")
        return (
            "CLASS_EXCLUDED_OTHER",
            f"class {cls} ({cname}) -- not in BTL Golden Trio taxonomy. Dropped.",
            bbox,
        )

    # Gate 2 -- degenerate / out-of-frame box
    if xmin_n < 0.0 or ymin_n < 0.0:
        return (
            "NEGATIVE_EXTENT",
            f"bbox extends outside frame boundary (xmin_n={xmin_n:.4f}, "
            f"ymin_n={ymin_n:.4f}). Likely heavily truncated at image edge.",
            bbox,
        )

    # Gate 3 -- tiny box
    if w_px < MIN_PX or h_px < MIN_PX:
        return (
            "TINY_BOX",
            f"box too small: w={w_px:.1f}px, h={h_px:.1f}px < {MIN_PX}px minimum "
            f"(btl_gt_alignment.py line 324).",
            bbox,
        )

    # Gate 4 -- truncation threshold
    if trunc_val > TRUNC_THRESH:
        return (
            "TRUNCATED",
            f"truncated={trunc_val:.3f} > {TRUNC_THRESH} threshold "
            f"(btl_gt_alignment.py line 326). "
            f"Frame-boundary instances that touch the edge are flagged here by Synscapes.",
            bbox,
        )

    # Gate 5 -- occlusion threshold
    if occl_val > OCCL_THRESH:
        return (
            "OCCLUDED",
            f"occluded={occl_val:.3f} > {OCCL_THRESH} threshold "
            f"(btl_gt_alignment.py line 328).",
            bbox,
        )

    # Passed all per-instance gates -- it SHOULD be in the COCO
    btl_idx  = _SYN_CLASS_MAP[cls]
    btl_name = _BTL_CAT_NAME[btl_idx]
    return (
        "IN_COCO",
        f"Passed all gates. Expected in COCO as category_id={_BTL_CAT_ID[btl_idx]} "
        f"({btl_name}). Area ~ {w_px*h_px:.0f} px?.",
        bbox,
    )


# ============================================================================
#  PRINTING HELPERS
# ============================================================================

PANEL_WIDTH = 80
COL = {
    "CLASS_EXCLUDED_RIDER":      "[--] EXCLUDED",
    "CLASS_EXCLUDED_BICYCLE":    "[--] EXCLUDED",
    "CLASS_EXCLUDED_MOTORCYCLE": "[--] EXCLUDED",
    "CLASS_EXCLUDED_OTHER":      "[--] EXCLUDED",
    "TRUNCATED":                 "[>>] FILTERED",
    "OCCLUDED":                  "[>>] FILTERED",
    "TINY_BOX":                  "[>>] FILTERED",
    "NEGATIVE_EXTENT":           "[>>] FILTERED",
    "IMAGE_PRUNED":              "[XX] PRUNED  ",
    "IN_COCO":                   "[OK] IN COCO ",
    "INTEGRITY_GAP":             "[!!] INT.GAP ",  # passed all gates but absent upstream
}

def _hr(char: str = "-", width: int = PANEL_WIDTH) -> None:
    print(char * width)

def _section(title: str) -> None:
    print()
    _hr("=")
    print(f"  {title}")
    _hr("=")


# ============================================================================
#  MAIN DIAGNOSTIC
# ============================================================================

def run_diagnostic(
    image_id: str,
    ws: Path,
    show_kept: bool = False,
) -> None:

    stem = str(image_id).lstrip("0") or "0"   # meta files are stored as "1.json" not "00001.json"
    # Try both zero-padded and plain forms
    meta_p = _meta_path(ws, stem)
    if not meta_p.exists():
        # Some pipelines zero-pad to 5 digits
        meta_p_padded = _meta_path(ws, image_id.zfill(5))
        if meta_p_padded.exists():
            meta_p = meta_p_padded
            stem   = image_id.zfill(5)
        else:
            print(f"\n[ERROR] Meta JSON not found for image_id={image_id}")
            print(f"        Tried: {_meta_path(ws, stem)}")
            print(f"        Tried: {_meta_path(ws, image_id.zfill(5))}")
            sys.exit(1)

    coco_p = _phase0_coco(ws)
    if not coco_p.exists():
        print(f"\n[ERROR] Phase 0 COCO not found: {coco_p}")
        print("        Run btl_phase0_engine.py or btl_gt_alignment.py first.")
        sys.exit(1)

    int_coco_p = _intermediate_coco(ws)

    # -- Load -----------------------------------------------------------------
    print(f"\n  Loading meta         : {meta_p.relative_to(ws)}")
    meta = load_json(meta_p)

    print(f"  Loading COCO (final) : {coco_p.relative_to(ws)}")
    stem_to_img, ann_by_img = load_coco_index(coco_p)

    # Load intermediate COCO (upstream annotation source before btl_gt_alignment)
    int_anns_for_img: list[dict] = []
    int_areas_by_cat: dict[int, set] = {}   # {cat_id -> set of rounded areas}
    int_coco_loaded = False
    if int_coco_p.exists():
        print(f"  Loading COCO (inter) : {int_coco_p.relative_to(ws)}")
        int_stem_to_img, int_ann_by_img = load_coco_index(int_coco_p)
        int_img = int_stem_to_img.get(stem)
        if int_img:
            int_anns_for_img = int_ann_by_img.get(int_img["id"], [])
            for ann in int_anns_for_img:
                cid  = ann.get("category_id", -1)
                area = round(ann.get("area", 0), 0)
                int_areas_by_cat.setdefault(cid, set()).add(area)
        int_coco_loaded = True
    else:
        print(f"  [WARN] Intermediate COCO not found: {int_coco_p}")

    # -- Camera intrinsics -----------------------------------------------------
    intr = meta.get("camera", {}).get("intrinsic", {})
    W    = float(intr.get("resx", 1440))
    H    = float(intr.get("resy", 720))

    # -- Raw meta instances ----------------------------------------------------
    classes   = meta.get("instance", {}).get("class",     {})
    bbox2d    = meta.get("instance", {}).get("bbox2d",    {})
    truncated = meta.get("instance", {}).get("truncated", {})
    occluded  = meta.get("instance", {}).get("occluded",  {})

    # -- Is the image in the final COCO? ---------------------------------------
    coco_img    = stem_to_img.get(stem)
    image_pruned = coco_img is None
    coco_anns: list[dict] = []
    if coco_img is not None:
        coco_anns = ann_by_img.get(coco_img["id"], [])

    # -- Scene-level summary ---------------------------------------------------
    scene = meta.get("scene", {})

    # -- Classify every raw instance -------------------------------------------
    results: list[dict] = []
    for iid, cls in sorted(classes.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
        b         = bbox2d.get(iid, {})
        trunc_val = float(truncated.get(iid, 0.0))
        occl_val  = float(occluded.get(iid, 0.0))

        if image_pruned:
            code    = "IMAGE_PRUNED"
            reason  = (
                "Image absent from phase0_final COCO. "
                "Removed by _best_subset JSD balancer (btl_phase0_engine.py) or "
                "median hard-gate rejection in btl_balance_hf_slice.py. "
                "Check the scale_record.json -- if measured_median < 3,632 px? the "
                "balancer PREFERRED large-bbox images, so this image was dropped for "
                "class-distribution reasons, not scale reasons."
            )
            xmin_px = float(b.get("xmin", 0)) * W
            xmax_px = float(b.get("xmax", 0)) * W
            ymin_px = float(b.get("ymin", 0)) * H
            ymax_px = float(b.get("ymax", 0)) * H
            w_px    = xmax_px - xmin_px
            h_px    = ymax_px - ymin_px
            bbox = {
                "xmin_n": round(float(b.get("xmin", 0)), 5),
                "xmax_n": round(float(b.get("xmax", 0)), 5),
                "ymin_n": round(float(b.get("ymin", 0)), 5),
                "ymax_n": round(float(b.get("ymax", 0)), 5),
                "xmin_px": round(xmin_px, 1), "xmax_px": round(xmax_px, 1),
                "ymin_px": round(ymin_px, 1), "ymax_px": round(ymax_px, 1),
                "w_px": round(w_px, 1), "h_px": round(h_px, 1),
                "area_px2": round(w_px * h_px, 1),
            }
        else:
            code, reason, bbox = classify_instance(
                iid, cls, b, trunc_val, occl_val, W, H
            )
            # Cross-check: if our classifier says IN_COCO, verify it's actually
            # in the intermediate COCO. If absent, it was lost upstream.
            if code == "IN_COCO" and int_coco_loaded and int_areas_by_cat:
                btl = _SYN_CLASS_MAP.get(cls, -1)
                # Expected COCO category_id for this BTL class
                expected_cid = _BTL_CAT_ID.get(btl, -1)
                inst_area = round(bbox.get("area_px2", 0), 0)
                area_set  = int_areas_by_cat.get(expected_cid, set())
                # Area match within 2% tolerance
                matched = any(abs(a - inst_area) / max(inst_area, 1) < 0.02 for a in area_set)
                if not matched:
                    code   = "INTEGRITY_GAP"
                    reason = (
                        f"Passed all known filter gates (class={cls}/{_SYN_CLASS_NAME.get(cls)}, "
                        f"occl={trunc_val:.3f}, trunc={occl_val:.3f}, area={inst_area:.0f} px2) "
                        f"but ABSENT from upstream synscapes_train_coco.json. "
                        f"Root cause: the original annotation builder that produced "
                        f"synscapes_train_coco.json applied an undocumented filter "
                        f"(likely a depth/distance threshold or a per-image quota). "
                        f"This is the INTEGRITY GAP targeted by btl_gt_alignment.py Step 1. "
                        f"Re-run btl_gt_alignment.py --step 1 to replace this image "
                        f"with a correctly-annotated alternate."
                    )

        cname = _SYN_CLASS_NAME.get(cls, f"cls_{cls}")
        results.append({
            "iid":       iid,
            "cls":       cls,
            "cname":     cname,
            "trunc":     trunc_val,
            "occl":      occl_val,
            "bbox":      bbox,
            "code":      code,
            "reason":    reason,
        })

    # -- Cross-check: COCO annotations that passed all filters -----------------
    # Detect any "ghost" annotations in COCO not explained by our classifier
    in_coco_predicted = {r["iid"] for r in results if r["code"] == "IN_COCO"}
    coco_count_by_cat: dict[int, int] = {}
    for ann in coco_anns:
        coco_count_by_cat[ann["category_id"]] = coco_count_by_cat.get(ann["category_id"], 0) + 1

    # -- PRINT: PANEL 1 -- Scene Overview ---------------------------------------
    _section(f"PANEL 0 -- Scene Overview  (image_id={image_id}, stem={stem})")
    print(f"  Image resolution : {int(W)} x {int(H)} px")
    print(f"  Total instances in meta : {len(classes)}")
    print()
    print(f"  Scene-level counts (from meta.scene):")
    for key in (
        "num_pedestrians", "num_bicyclists", "num_motorcyclists",
        "num_cars", "num_trucks", "num_buses", "num_trains",
    ):
        v = scene.get(key, "N/A")
        print(f"    {key:<30} {v}")
    print()
    print(f"  Distance stats (mean metres, from meta.scene):")
    for key in (
        "dist_pedestrians_mean", "dist_bicyclists_mean",
        "dist_cars_mean", "dist_trucks_mean",
    ):
        v = scene.get(key)
        if v is not None:
            print(f"    {key:<35} {v:.1f} m")

    # -- PRINT: PANEL 1 -- Raw Meta ---------------------------------------------
    _section("PANEL 1 -- RAW Synscapes Meta Instances")
    print(f"  {'IID':<12} {'CLS':>4} {'CLASS_NAME':<16} {'TRUNC':>7} {'OCCL':>7} "
          f"{'W_PX':>7} {'H_PX':>7} {'AREA_PX2':>10}")
    _hr()
    for r in results:
        b    = r["bbox"]
        area = b.get("area_px2", 0)
        print(
            f"  {r['iid']:<12} {r['cls']:>4} {r['cname']:<16} "
            f"{r['trunc']:>7.3f} {r['occl']:>7.3f} "
            f"{b.get('w_px', 0):>7.1f} {b.get('h_px', 0):>7.1f} {area:>10.1f}"
        )

    # -- PRINT: PANEL 2 -- Processed COCO --------------------------------------
    _section("PANEL 2 -- Processed COCO Annotations (phase0_final)")
    if image_pruned:
        print(f"  *** IMAGE NOT IN COCO -- entire image was pruned by the balancer ***")
        print(f"  Check btl_balance_hf_slice.py median hard-gate and JSD subset selection.")
    elif not coco_anns:
        print(f"  Image IS in COCO (id={coco_img['id']}) but has ZERO annotations.")
        print(f"  This is an integrity-gap image. btl_gt_alignment.py Step 1 should have")
        print(f"  replaced it with a correctly-labelled alternate.")
    else:
        print(f"  Image in COCO : id={coco_img['id']}, file={coco_img.get('file_name','?')}")
        print(f"  Annotation count : {len(coco_anns)}")
        print()
        print(f"  {'ANN_ID':<10} {'CAT_ID':>7} {'CAT_NAME':<14} {'BBOX_XYWH':<35} {'AREA_PX2':>10}")
        _hr()
        for ann in sorted(coco_anns, key=lambda a: a.get("id", 0)):
            cat_id   = ann.get("category_id", "?")
            cat_name = {1: "car", 2: "pedestrian", 3: "truck"}.get(cat_id, f"cat_{cat_id}")
            bbox     = ann.get("bbox", [0, 0, 0, 0])
            bbox_str = f"[{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]"
            area     = ann.get("area", bbox[2] * bbox[3] if len(bbox) == 4 else 0)
            print(f"  {ann.get('id', '?'):<10} {cat_id:>7} {cat_name:<14} {bbox_str:<35} {area:>10.1f}")

    # -- PRINT: PANEL 3 -- Delta ------------------------------------------------
    _section("PANEL 3 -- Delta: Why Each Instance Was Dropped")
    print(f"  {'STATUS':<14} {'IID':<12} {'CLASS':<22} {'TRUNC':>7} {'OCCL':>7}  REASON")
    _hr()
    for r in results:
        status  = COL.get(r["code"], r["code"])
        cinfo   = f"cls {r['cls']} ({r['cname']})"
        # Truncate reason to fit terminal
        reason  = r["reason"][:200]
        if not show_kept and r["code"] == "IN_COCO":
            continue
        print(f"  {status:<14} {r['iid']:<12} {cinfo:<22} {r['trunc']:>7.3f} {r['occl']:>7.3f}")
        # Wrap reason text
        for line in _wrap(reason, 72):
            print(f"    {line}")
        print()

    # -- PRINT: PANEL 4 -- Tally ------------------------------------------------
    _section("PANEL 4 -- Tally")
    tally: dict[str, int] = {}
    for r in results:
        tally[r["code"]] = tally.get(r["code"], 0) + 1

    for code, count in sorted(tally.items(), key=lambda kv: -kv[1]):
        marker = COL.get(code, code)
        print(f"  {marker}  {count:>4}  {code}")

    n_total    = len(results)
    n_excluded = sum(c for k, c in tally.items() if k.startswith("CLASS_EXCLUDED"))
    n_filtered = sum(c for k, c in tally.items() if k in ("TRUNCATED", "OCCLUDED", "TINY_BOX", "NEGATIVE_EXTENT"))
    n_pruned   = tally.get("IMAGE_PRUNED", 0)
    n_in_coco  = tally.get("IN_COCO", 0)

    n_integrity_gap_count = tally.get("INTEGRITY_GAP", 0)
    print()
    _hr()
    print(f"  Total raw instances      : {n_total:>4}")
    print(f"  Class-excluded  (H1)     : {n_excluded:>4}  (Rider Protocol -- by design)")
    print(f"  Visibility-filt.(H2)     : {n_filtered:>4}  (trunc/occl/size thresholds)")
    print(f"  Image-pruned    (H3)     : {n_pruned:>4}  (JSD or median balancer)")
    print(f"  Integrity gap   (H4/H2b) : {n_integrity_gap_count:>4}  *** UPSTREAM BUILDER BUG ***")
    print(f"  Survived -> in COCO      : {n_in_coco:>4}")
    print(f"  Actual COCO ann count    : {len(coco_anns):>4}")

    # -- PRINT: REMEDY ---------------------------------------------------------
    _section("REMEDY ASSESSMENT")

    # Determine dominant cause
    dominant = max(tally.items(), key=lambda kv: kv[1])[0] if tally else "UNKNOWN"

    cyclist_excluded = sum(
        tally.get(k, 0)
        for k in ("CLASS_EXCLUDED_RIDER", "CLASS_EXCLUDED_BICYCLE", "CLASS_EXCLUDED_MOTORCYCLE")
    )
    ped_filtered = tally.get("TRUNCATED", 0) + tally.get("OCCLUDED", 0)
    n_integrity_gap = tally.get("INTEGRITY_GAP", 0)

    if n_integrity_gap > 0:
        print(f"""  ROOT CAUSE: HYPOTHESIS 4 -- UPSTREAM ANNOTATION BUILDER INTEGRITY GAP.
  *** THIS IS THE PRIMARY CAUSE OF MISSING FRONT-FACING PEDESTRIANS ***

  {n_integrity_gap} instance(s) passed all known filter gates (class map,
  truncation, occlusion, box size) but are ABSENT from the upstream
  synscapes_train_coco.json annotation file.

  These are typically the LARGEST, most visible pedestrians in the scene --
  the front-facing individuals closest to the camera with areas > 3,000 px^2.
  Their absence artificially depresses the pedestrian median bbox area and
  corrupts the Pedestrian Pivot F1 signal.

  The upstream gap was introduced by the script that originally converted
  Synscapes meta JSON files into synscapes_train_coco.json. That script
  likely applied an undocumented per-instance annotation quota, distance
  cutoff, or separate visibility threshold that is NOT reflected in any of
  our current pipeline scripts.

  btl_gt_alignment.py Step 1 (detect_synscapes_gaps + scrub_synscapes_gap)
  was SPECIFICALLY DESIGNED to detect and fix this gap by replacing corrupted
  images with correctly-labelled alternates drawn from the full 30k pool.

  REMEDY:
    1. Run the gap detection audit across all 7,539 cohort images:
         python phase0_data_prep/scripts/btl_gt_alignment.py --step 1 --ws .
       This will report the total number of integrity-gap images and, unless
       --dry-run is passed, replace them with corrected alternates.

    2. After replacement, verify pedestrian annotation counts increased:
         python phase0_data_prep/scripts/btl_class_unification.py --ws .
       Check that Pedestrian% increased and global median bbox area rose
       toward the 3,632 px^2 target.

    3. If the gap affects > 10% of images, consider rebuilding
       synscapes_train_coco.json from scratch using btl_gt_alignment.py's
       _build_syn_annotation_from_meta() which correctly applies only the
       documented gates (trunc > 0.85, occl > 0.90, w/h > 2px).

  LONG-TERM FIX:
    Replace synscapes_train_coco.json with an annotation file built directly
    from the meta JSON files using the _build_syn_annotation_from_meta()
    function in btl_gt_alignment.py, bypassing the legacy builder entirely.
""")

    if image_pruned:
        print("""  ROOT CAUSE: HYPOTHESIS 3 (Scale-Gap Pruning / JSD Balancer).

  The entire image was removed from the cohort by the random-subset balancer
  in btl_phase0_engine.py (_best_subset) or the median hard-gate in
  btl_balance_hf_slice.py.

  REMEDY:
    A. Check scale_record.json -- if measured_median_px2 < 3,632 the balancer
       was TRYING to increase median (preferring large boxes). The image was
       likely removed for CLASS distribution reasons (too many pedestrians,
       JSD penalty).
    B. Increase BALANCE_TRIALS (currently 2,000) in btl_phase0_engine.py to
       allow the balancer to find a feasible subset that INCLUDES this image.
    C. If the median hard-gate in btl_balance_hf_slice.py is too tight (+/-5%),
       increase balance_slice_median_tolerance_pct in protocol_constants.yaml
       to +/-10% temporarily. This widens the feasible pool.
    D. Re-run: python phase0_data_prep/scripts/btl_phase0_engine.py --workspace .
""")
    elif cyclist_excluded > 0 and n_filtered == 0:
        print(f"""  ROOT CAUSE: HYPOTHESIS 1 (Strict Negative Class Filter) -- CONFIRMED.

  {cyclist_excluded} cyclist/bicycle/rider instances were dropped because
  _SYN_CLASS_MAP in btl_gt_alignment.py intentionally excludes:
    ? class 25 (rider)    -- cyclist or motorcyclist on vehicle
    ? class 33 (bicycle)  -- standalone bicycle asset
    ? class 32 (motorcycle)

  These are NOT remapped to category_id=0 (background). They are COMPLETELY
  ABSENT from the COCO annotations list. The loss function never sees them --
  not even as hard negatives. This is BY DESIGN per the Pedestrian Pivot:
  the "pedestrian" class must be pure (individuals on foot only).

  REMEDY (if cyclists must be re-introduced as hard negatives):
    A. Add a 4th category "cyclist" (id=4) to BTL_CATEGORIES and add
       class 25 -> 3 and class 33 -> 3 to _SYN_CLASS_MAP. This breaks
       the Golden Trio protocol -- JSD gates will need recalibration.
    B. OR: Keep cyclists excluded but add them as CROWD annotations
       (iscrowd=1) so the loss function masks them during training. This
       prevents false-negative penalisation without expanding the taxonomy.
    C. If the intent is to CONFIRM correct behaviour (cyclists are background
       noise and the model should learn to ignore them), no action is needed.
       Document this as a known design decision in BTL_EXPERIMENT_PLAN.md.
""")
    elif ped_filtered > 0:
        print(f"""  ROOT CAUSE: HYPOTHESIS 2 (Visibility & Truncation Thresholds).

  {ped_filtered} pedestrian/vehicle annotations were dropped by the
  truncation (>{TRUNC_THRESH}) or occlusion (>{OCCL_THRESH}) thresholds in
  btl_gt_alignment.py (_build_syn_annotation_from_meta, lines 326-329).

  These thresholds are currently very lenient. If front-facing pedestrians
  near the frame boundary are being flagged as 'truncated' by the Synscapes
  simulator even though they are mostly visible (the simulator may set
  truncated=1.0 when xmin=0 or xmax=1.0 regardless of actual visibility),
  this is the Frame-Boundary Truncation Bug.

  REMEDY:
    A. For class 24 (person) instances, replace the truncation gate with a
       VISIBILITY proxy: compute what fraction of the COCO bbox falls within
       [0, W] x [0, H] and drop only if < 0.25 (industry standard).
    B. Loosen the truncation threshold to > 0.95 for pedestrians only.
    C. Re-run btl_gt_alignment.py --step 1 after the threshold change to
       rebuild the integrity-gap scrub for affected images.
""")
    elif n_in_coco == 0 and n_total > 0:
        print("""  ROOT CAUSE: COMBINED -- all instances excluded by class filter.

  Every instance in this scene belongs to a class not in the BTL taxonomy
  (e.g. trains, bicycles). The image may still be in the COCO as a
  background / negative sample (zero annotations) if the balancer kept it.
  Verify: does the cohort intentionally include annotation-free negatives?
""")
    else:
        print(f"""  No anomaly detected for image_id={image_id}.
  {n_in_coco} instance(s) survived all filters and appear in COCO.
  Run with --show-kept to see the full instance table including survivors.
""")

    # -- Scale record context ---------------------------------------------------
    scale_record = ws / "Datasets" / "cache" / "btl" / "phase0_final" / "synscapes" / "scale_record.json"
    if scale_record.exists():
        try:
            sr = load_json(scale_record)
            med_px2 = sr.get("measured_median_px2", "?")
            sf      = sr.get("scale_factor", "?")
            print(f"  Context -- scale_record.json:")
            print(f"    measured_median_px2 : {med_px2}")
            print(f"    scale_factor        : {sf}")
            if isinstance(med_px2, (int, float)) and med_px2 < 3632:
                print(f"    NOTE: Measured median ({med_px2:.0f}) < target (3,632). "
                      f"Balancer PREFERRED larger-bbox images. H3 (scale-pruning of "
                      f"large pedestrians) is UNLIKELY for this cohort.")
        except Exception:
            pass

    print()
    _hr("=")
    print()


# ============================================================================
#  TEXT WRAP HELPER
# ============================================================================

def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for w in words:
        if current and len(current) + 1 + len(w) > width:
            lines.append(current)
            current = w
        else:
            current = (current + " " + w).strip()
    if current:
        lines.append(current)
    return lines


# ============================================================================
#  CLI
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Synscapes bbox-drop delta diagnostic -- one image at a time."
    )
    ap.add_argument(
        "--image-id", "-i", required=True,
        help="Synscapes image ID (e.g. 1, 4509, 00001). Stem of meta/{id}.json.",
    )
    ap.add_argument(
        "--ws", "--workspace", default=None,
        help="Workspace root directory (default: auto-discover via docs/AGENT_CONTEXT.md or CLAUDE.md).",
    )
    ap.add_argument(
        "--show-kept", action="store_true",
        help="Also print instances that successfully made it into the COCO.",
    )
    args = ap.parse_args()

    ws = Path(args.ws).resolve() if args.ws else find_workspace()
    print(f"\n  Workspace : {ws}")

    run_diagnostic(image_id=args.image_id, ws=ws, show_kept=args.show_kept)
    return 0


if __name__ == "__main__":
    sys.exit(main())
