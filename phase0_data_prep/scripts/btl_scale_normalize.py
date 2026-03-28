#!/usr/bin/env python3
"""
btl_scale_normalize.py — Scale-normalize synthetic datasets for BTL protocol.

Problem
-------
All three synthetic sets have median bbox area well below the 3,632 px² protocol
target (Synscapes ~2,204, UrbanSyn ~2,072, RealDriveSim ~2,981), causing anchor /
RPN scale mismatch in YOLOv8 and Faster R-CNN when the model generalizes to real data.

Method: upscale + center-crop
------------------------------
For each image with current median M and target T:

    scale_factor s = sqrt(T / M)

    1. Resize image to (s·W, s·H)  — objects appear proportionally larger
    2. Center-crop back to (W, H)   — preserves native resolution and FOV edges
    3. Shift bbox coordinates:
           x' = x·s − (s·W − W)/2       (same for y)
           w' = w·s  ,  h' = h·s
    4. Clip to [0, W] × [0, H]; drop boxes with area < min_area_px2 or
       that are >50% outside the crop.

After the transform, median bbox area ≈ T  (exact value depends on distribution
tails, verified by --dry-run output).

Input / output
--------------
Reads a COCO-format JSON + source image directory.
Writes scaled images to --out-img-dir and an updated COCO JSON to --out-json.
Original files are never modified.

Usage (repo root)
-----------------
  # 1. Dry-run — print expected scale + stats, write nothing:
  python phase0_data_prep/scripts/btl_scale_normalize.py \\
      --coco   Datasets/cache/synscapes_train_coco.json \\
      --img-root Datasets/synthetic/Synscapes \\
      --dataset synscapes \\
      --dry-run

  # 2. Full run:
  python phase0_data_prep/scripts/btl_scale_normalize.py \\
      --coco   Datasets/cache/synscapes_train_coco.json \\
      --img-root Datasets/synthetic/Synscapes \\
      --out-json Datasets/cache/synscapes_scaled_coco.json \\
      --out-img-dir Datasets/synthetic/Synscapes_scaled \\
      --dataset synscapes

  # 3. All three datasets in one shot:
  python phase0_data_prep/scripts/btl_scale_normalize.py --all --workspace .
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
for _p in (_SCRIPTS, str(_PM)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

TARGET_MEDIAN_PX2 = 3632.0
MIN_BOX_AREA_PX2  = 4.0      # drop boxes smaller than 2×2 after transform
MIN_BOX_KEEP_FRAC = 0.50     # drop if >50% of original box area falls outside crop

# Pre-measured medians (from audit); overridden by --current-median if provided
_KNOWN_MEDIANS: dict[str, float] = {
    "synscapes":    2204.0,
    "urbansyn":     2072.0,
    "realdrivesim": 1809.0,  # confirmed by clean notebook re-run 2026-03-27
}

# Default COCO JSON / image roots relative to workspace
_DEFAULTS: dict[str, dict[str, str]] = {
    "synscapes": {
        "coco":        "Datasets/cache/synscapes_train_coco.json",
        "img_root":    "Datasets/synthetic/Synscapes",
        "out_json":    "Datasets/cache/synscapes_scaled_coco.json",
        "out_img_dir": "Datasets/synthetic/Synscapes_scaled",
    },
    "urbansyn": {
        "coco":        "Datasets/cache/urbansyn_train_coco.json",
        "img_root":    "Datasets/synthetic/UrbanSyn",
        "out_json":    "Datasets/cache/urbansyn_scaled_coco.json",
        "out_img_dir": "Datasets/synthetic/UrbanSyn_scaled",
    },
    "realdrivesim": {
        "coco":        "Datasets/cache/realdrivesim_train_coco.json",
        "img_root":    "Datasets/synthetic/RealDriveSim",
        "out_json":    "Datasets/cache/realdrivesim_scaled_coco.json",
        "out_img_dir": "Datasets/synthetic/RealDriveSim_scaled",
    },
}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

class ScaleParams(NamedTuple):
    scale:    float   # s = sqrt(target / current_median)
    W:        int     # native image width
    H:        int     # native image height
    crop_x0:  float   # left edge of crop in scaled space
    crop_y0:  float   # top  edge of crop in scaled space


def compute_scale(current_median: float, target: float = TARGET_MEDIAN_PX2) -> float:
    """Return upscale factor needed so that median bbox area ≈ target."""
    if current_median <= 0:
        raise ValueError(f"current_median must be positive, got {current_median}")
    return math.sqrt(target / current_median)


def scale_params_for(W: int, H: int, s: float) -> ScaleParams:
    crop_x0 = (s * W - W) / 2.0
    crop_y0 = (s * H - H) / 2.0
    return ScaleParams(s, W, H, crop_x0, crop_y0)


def transform_bbox(
    x: float, y: float, w: float, h: float,
    sp: ScaleParams,
) -> tuple[float, float, float, float] | None:
    """
    Apply upscale+crop to a COCO [x, y, w, h] bbox.
    Returns None if box should be dropped.
    """
    # Scale
    xs = x * sp.scale - sp.crop_x0
    ys = y * sp.scale - sp.crop_y0
    ws = w * sp.scale
    hs = h * sp.scale

    # Clip to image bounds
    x1 = max(0.0, xs)
    y1 = max(0.0, ys)
    x2 = min(float(sp.W), xs + ws)
    y2 = min(float(sp.H), ys + hs)

    clipped_w = x2 - x1
    clipped_h = y2 - y1

    if clipped_w <= 0 or clipped_h <= 0:
        return None  # completely outside crop

    # Drop if too much of the box was cropped away
    original_area = ws * hs
    clipped_area  = clipped_w * clipped_h
    if original_area > 0 and clipped_area / original_area < MIN_BOX_KEEP_FRAC:
        return None

    # Drop if result is too small
    if clipped_area < MIN_BOX_AREA_PX2:
        return None

    return x1, y1, clipped_w, clipped_h


# ---------------------------------------------------------------------------
# COCO JSON helpers
# ---------------------------------------------------------------------------

def load_coco(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_median_from_coco(coco: dict) -> float:
    areas = [float(a["area"]) for a in coco.get("annotations", []) if a.get("area", 0) > 0]
    if not areas:
        # Fallback: compute from bbox w*h
        for a in coco.get("annotations", []):
            b = a.get("bbox", [])
            if len(b) == 4:
                areas.append(float(b[2]) * float(b[3]))
    return float(np.median(areas)) if areas else float("nan")


def native_resolution_from_coco(coco: dict) -> tuple[int, int] | None:
    """Return (W, H) of first image with valid dimensions."""
    for im in coco.get("images", []):
        w, h = im.get("width", 0), im.get("height", 0)
        if w > 0 and h > 0:
            return int(w), int(h)
    return None


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------

def _resolve_img_path(file_name: str, img_root: Path) -> Path | None:
    """Resolve COCO file_name to an absolute path, trying common layouts."""
    # Absolute already
    p = Path(file_name)
    if p.is_absolute() and p.is_file():
        return p
    # Relative to img_root
    cand = img_root / file_name
    if cand.is_file():
        return cand
    # Strip leading path components until a match is found
    parts = Path(file_name).parts
    for i in range(len(parts)):
        cand = img_root / Path(*parts[i:])
        if cand.is_file():
            return cand
    return None


def scale_and_crop_image(src: Path, dst: Path, s: float, W: int, H: int) -> bool:
    """
    Read src, upscale by s, center-crop to (W, H), write to dst.
    Returns True on success.
    """
    if not _HAS_CV2:
        raise RuntimeError("opencv-python is required for image processing. "
                           "pip install opencv-python")

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return False

    h0, w0 = img.shape[:2]
    new_w = max(1, round(w0 * s))
    new_h = max(1, round(h0 * s))

    # Upscale
    scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Center crop
    x0 = (new_w - W) // 2
    y0 = (new_h - H) // 2
    x0 = max(0, min(x0, new_w - W))
    y0 = max(0, min(y0, new_h - H))
    cropped = scaled[y0:y0 + H, x0:x0 + W]

    dst.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst), cropped)
    return bool(ok)


# ---------------------------------------------------------------------------
# Core: process one dataset
# ---------------------------------------------------------------------------

def process_dataset(
    coco_path: Path,
    img_root: Path,
    out_json: Path,
    out_img_dir: Path,
    dataset_name: str,
    current_median: float | None,
    target: float,
    dry_run: bool,
    verbose: bool,
) -> dict:
    """
    Scale-normalize one dataset. Returns summary stats dict.
    """
    print(f"\n{'='*60}")
    print(f"Dataset : {dataset_name}")
    print(f"COCO    : {coco_path}")
    print(f"ImgRoot : {img_root}")
    if not dry_run:
        print(f"OutJSON : {out_json}")
        print(f"OutImgs : {out_img_dir}")

    if not coco_path.is_file():
        print(f"  ERROR: COCO JSON not found: {coco_path}")
        return {"dataset": dataset_name, "status": "error_missing_coco"}

    coco = load_coco(coco_path)
    n_images_in = len(coco.get("images", []))
    n_anns_in   = len(coco.get("annotations", []))

    # Measure current median
    measured_median = compute_median_from_coco(coco)
    med = current_median if current_median is not None else measured_median
    print(f"\n  Measured median  : {measured_median:,.1f} px²")
    if current_median is not None:
        print(f"  Override median  : {current_median:,.1f} px²  (--current-median)")
    print(f"  Target median    : {target:,.1f} px²")

    s = compute_scale(med, target)
    print(f"  Scale factor (s) : {s:.4f}  (upscale ×{s:.3f} then center-crop)")

    # Native resolution
    wh = native_resolution_from_coco(coco)
    if wh is None:
        print("  ERROR: no valid image dimensions found in COCO JSON")
        return {"dataset": dataset_name, "status": "error_no_resolution"}
    W, H = wh
    print(f"  Native resolution: {W}×{H}")

    sp = scale_params_for(W, H, s)

    # Build image_id → image dict
    img_by_id: dict[int, dict] = {im["id"]: im for im in coco["images"]}

    # Transform annotations
    new_anns: list[dict] = []
    n_drop_geom = 0
    areas_after: list[float] = []

    for ann in coco.get("annotations", []):
        b = ann.get("bbox", [])
        if len(b) != 4:
            n_drop_geom += 1
            continue
        result = transform_bbox(float(b[0]), float(b[1]), float(b[2]), float(b[3]), sp)
        if result is None:
            n_drop_geom += 1
            continue
        x1, y1, nw, nh = result
        area = nw * nh
        areas_after.append(area)
        new_ann = dict(ann)
        new_ann["bbox"] = [round(x1, 2), round(y1, 2), round(nw, 2), round(nh, 2)]
        new_ann["area"] = round(area, 2)
        new_anns.append(new_ann)

    median_after = float(np.median(areas_after)) if areas_after else float("nan")
    pct_drop = 100.0 * n_drop_geom / max(n_anns_in, 1)

    print(f"\n  Annotations before : {n_anns_in:,}")
    print(f"  Annotations after  : {len(new_anns):,}  (dropped {n_drop_geom:,} = {pct_drop:.1f}%)")
    print(f"  Median bbox area before : {measured_median:,.1f} px²")
    print(f"  Median bbox area after  : {median_after:,.1f} px²")
    dev_pct = 100.0 * abs(median_after - target) / target
    status_sym = "✓" if dev_pct <= 15.0 else "✗"
    print(f"  Deviation from target   : {dev_pct:.1f}%  [{status_sym} {'PASS' if dev_pct <= 15.0 else 'FLAG'}]")

    if dry_run:
        print("\n  DRY-RUN — no files written.")
        return {
            "dataset": dataset_name,
            "status": "dry_run",
            "scale_factor": round(s, 4),
            "median_before": round(measured_median, 1),
            "median_after": round(median_after, 1),
            "target": target,
            "dev_pct": round(dev_pct, 2),
            "n_anns_before": n_anns_in,
            "n_anns_after": len(new_anns),
            "n_drop_geom": n_drop_geom,
        }

    # -----------------------------------------------------------------------
    # Write scaled images
    # -----------------------------------------------------------------------
    print(f"\n  Writing scaled images → {out_img_dir} ...")
    n_img_ok = 0
    n_img_fail = 0
    new_images: list[dict] = []
    images_skipped_ids: set[int] = set()

    for im in coco.get("images", []):
        src = _resolve_img_path(im["file_name"], img_root)
        if src is None:
            if verbose:
                print(f"    WARN: image not found on disk: {im['file_name']}")
            n_img_fail += 1
            images_skipped_ids.add(im["id"])
            continue

        # Output path: preserve relative structure under out_img_dir
        try:
            rel = src.relative_to(img_root)
        except ValueError:
            rel = Path(src.name)
        dst = out_img_dir / rel

        ok = scale_and_crop_image(src, dst, s, W, H)
        if ok:
            new_im = dict(im)
            new_im["file_name"] = str(rel).replace("\\", "/")
            new_im["width"]  = W
            new_im["height"] = H
            new_images.append(new_im)
            n_img_ok += 1
        else:
            if verbose:
                print(f"    WARN: failed to scale {src}")
            n_img_fail += 1
            images_skipped_ids.add(im["id"])

        if n_img_ok % 1000 == 0 and n_img_ok > 0:
            print(f"    {n_img_ok:,} images written...", flush=True)

    # Drop annotations for images that failed
    if images_skipped_ids:
        new_anns = [a for a in new_anns if a["image_id"] not in images_skipped_ids]

    print(f"  Images written : {n_img_ok:,}  failed : {n_img_fail:,}")

    # -----------------------------------------------------------------------
    # Write updated COCO JSON
    # -----------------------------------------------------------------------
    new_coco = dict(coco)
    new_coco["images"]      = new_images
    new_coco["annotations"] = new_anns
    if "info" not in new_coco:
        new_coco["info"] = {}
    new_coco["info"]["scale_normalization"] = {
        "scale_factor":    round(s, 4),
        "target_median":   target,
        "median_before":   round(measured_median, 1),
        "median_after":    round(median_after, 1),
        "dataset":         dataset_name,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(new_coco), encoding="utf-8")
    print(f"  COCO JSON written: {out_json}")

    return {
        "dataset":       dataset_name,
        "status":        "ok",
        "scale_factor":  round(s, 4),
        "median_before": round(measured_median, 1),
        "median_after":  round(median_after, 1),
        "target":        target,
        "dev_pct":       round(dev_pct, 2),
        "n_images_in":   n_images_in,
        "n_images_out":  n_img_ok,
        "n_anns_before": n_anns_in,
        "n_anns_after":  len(new_anns),
        "n_drop_geom":   n_drop_geom,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Scale-normalize BTL synthetic datasets to target 3,632 px² median bbox",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", choices=list(_DEFAULTS), metavar="NAME",
                      help="One of: synscapes | urbansyn | realdrivesim")
    mode.add_argument("--all", action="store_true",
                      help="Process all three datasets using default paths")

    ap.add_argument("--workspace", type=Path, default=Path("."),
                    help="Repo root for resolving default paths (default: .)")
    ap.add_argument("--coco",        type=Path, help="Input COCO JSON")
    ap.add_argument("--img-root",    type=Path, help="Source image directory")
    ap.add_argument("--out-json",    type=Path, help="Output COCO JSON path")
    ap.add_argument("--out-img-dir", type=Path, help="Output scaled image directory")
    ap.add_argument("--current-median", type=float, default=None,
                    help="Override measured median (px²) for scale factor computation")
    ap.add_argument("--target", type=float, default=TARGET_MEDIAN_PX2,
                    help=f"Target median bbox area in px² (default: {TARGET_MEDIAN_PX2})")
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute and print stats; write nothing")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not _HAS_CV2 and not args.dry_run:
        print("ERROR: opencv-python is required for image processing.")
        print("  pip install opencv-python")
        return 1

    ws = args.workspace.resolve()

    # Build list of (dataset_name, paths) to process
    jobs: list[tuple[str, Path, Path, Path, Path, float | None]] = []

    datasets_to_run = list(_DEFAULTS.keys()) if args.all else [args.dataset]

    for ds in datasets_to_run:
        defs = _DEFAULTS[ds]

        coco        = args.coco        if (not args.all and args.coco)        else ws / defs["coco"]
        img_root    = args.img_root    if (not args.all and args.img_root)    else ws / defs["img_root"]
        out_json    = args.out_json    if (not args.all and args.out_json)    else ws / defs["out_json"]
        out_img_dir = args.out_img_dir if (not args.all and args.out_img_dir) else ws / defs["out_img_dir"]
        cur_med     = args.current_median if (not args.all) else _KNOWN_MEDIANS.get(ds)

        jobs.append((ds, coco, img_root, out_json, out_img_dir, cur_med))

    results: list[dict] = []
    for ds, coco, img_root, out_json, out_img_dir, cur_med in jobs:
        r = process_dataset(
            coco_path=coco,
            img_root=img_root,
            out_json=out_json,
            out_img_dir=out_img_dir,
            dataset_name=ds,
            current_median=cur_med,
            target=args.target,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        results.append(r)

    # Summary table
    print(f"\n{'='*60}")
    print("SCALE NORMALISATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Dataset':<16} {'Scale':>7} {'Before':>10} {'After':>10} {'Dev%':>7} {'Status'}")
    print("-" * 60)
    for r in results:
        if r.get("status") in ("error_missing_coco", "error_no_resolution"):
            print(f"  {r['dataset']:<14}  {'ERROR':>7}")
            continue
        sym = "✓" if r.get("dev_pct", 99) <= 15.0 else "✗"
        print(
            f"  {r['dataset']:<14} "
            f"{r.get('scale_factor', 0):>7.4f} "
            f"{r.get('median_before', 0):>10,.1f} "
            f"{r.get('median_after', 0):>10,.1f} "
            f"{r.get('dev_pct', 0):>7.1f}% "
            f" {sym} {'PASS' if r.get('dev_pct', 99) <= 15.0 else 'FLAG'}"
        )
    print("-" * 60)
    print(f"Target: {args.target:,.0f} px²  (±15% band: "
          f"{args.target * 0.85:,.0f}–{args.target * 1.15:,.0f} px²)")

    if args.dry_run:
        print("\nDRY-RUN complete — no files written.")
    else:
        print("\nNext step: re-run btl_balance_hf_slice.py pointing to the scaled COCO JSONs.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
