#!/usr/bin/env python3
"""
Extract RealDriveSim RGB archives so ``resolve_coco_image_path`` finds PNGs on disk.

Required for **adverse_weather_batch_1** when only ``images__adverse_weather_batch_1.zip``
exists (creates ``rgb/scene_*/CS_FRONT/*.png`` under the dataset root).

Optional: normal / batch-2 zips if you want a fully materialized tree (large).

Usage (repo root):

  python phase0_data_prep/scripts/extract_rds_rgb_from_zips.py --workspace . --batch1-only
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract RDS image zips to disk paths expected by COCO")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--batch1-only", action="store_true", help="Only extract images__adverse_weather_batch_1.zip → rgb/")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    rds = ws / "Datasets/synthetic/RealDriveSim"
    if not rds.is_dir():
        print(f"ERROR: {rds}", file=sys.stderr)
        return 1

    todo: list[Path] = []
    z_b1 = rds / "images__adverse_weather_batch_1.zip"
    if z_b1.is_file() and not (rds / "rgb").is_dir():
        todo.append(z_b1)

    if not args.batch1_only:
        z_n = rds / "images__normal_weather_sampled.zip"
        if z_n.is_file() and not (rds / "images__normal_weather_sampled").is_dir():
            todo.append(z_n)
        z_b2 = rds / "images__adverse_weather_batch_2.zip"
        if z_b2.is_file():
            todo.append(z_b2)

    if not todo:
        print("Nothing to extract (dirs already present or zips missing).")
        return 0

    for zp in todo:
        print(f"Extracting {zp.name} → {rds} ...")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(rds)
        print("  done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
