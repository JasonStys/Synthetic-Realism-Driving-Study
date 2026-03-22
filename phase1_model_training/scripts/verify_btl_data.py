#!/usr/bin/env python3
"""
Verify UrbanSyn (or exported YOLO tree): rgb↔bbox pairing, counts, median bbox area.

Usage:
  python phase1_model_training/scripts/verify_btl_data.py
  python phase1_model_training/scripts/verify_btl_data.py --urbansyn-root Datasets/synthetic/UrbanSyn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT / "phase1_model_training") not in sys.path:
    sys.path.insert(0, str(_PROJECT / "phase1_model_training"))

from src.bbox_stats import report_scale_alignment  # noqa: E402


def load_bbox_json(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("instances", data.get("annotations", []))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urbansyn-root", type=Path, default=Path("Datasets/synthetic/UrbanSyn"))
    args = ap.parse_args()
    root = args.urbansyn_root.resolve()
    rgb_dir = root / "rgb"
    bbox_dir = root / "bbox2d"
    if not bbox_dir.is_dir():
        print(f"ERROR: Missing {bbox_dir}", file=sys.stderr)
        return 1

    areas: list[float] = []
    paired = 0
    missing_rgb = 0
    for jf in sorted(bbox_dir.glob("bbox2d_*.json")):
        idx = jf.stem.replace("bbox2d_", "", 1)
        im = rgb_dir / f"rgb_{idx}.png"
        if not im.is_file():
            missing_rgb += 1
            continue
        paired += 1
        for o in load_bbox_json(jf):
            bb = o.get("bbox", {})
            try:
                w = float(bb.get("xMax", 0) - bb.get("xMin", 0))
                h = float(bb.get("yMax", 0) - bb.get("yMin", 0))
            except (TypeError, ValueError):
                continue
            if w > 0 and h > 0:
                areas.append(w * h)

    med = float(np.median(areas)) if areas else float("nan")
    rep = report_scale_alignment(med, target=3632.0, tolerance_pct=15.0)

    print("UrbanSyn root:", root)
    print("BBox JSON files:", len(list(bbox_dir.glob("bbox2d_*.json"))))
    print("Paired rgb+bbox:", paired, "| missing rgb for json:", missing_rgb)
    print("Instances (boxes):", len(areas))
    print("Median bbox area (px²):", round(med, 2))
    print("Scale alignment vs ~3632:", rep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
