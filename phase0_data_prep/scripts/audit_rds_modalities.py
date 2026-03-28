#!/usr/bin/env python3
"""
Inventory RealDriveSim L3 modalities (RGB / LiDAR / 2D labels / calibration) per weather split.

Writes ``audit_rds_modalities.csv`` under ``--out-csv`` (default: phase0_data_prep/results).

Usage (repo root):

  python phase0_data_prep/scripts/audit_rds_modalities.py --workspace .
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from realdrivesim_layout import rds_modality_inventory_rows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="RealDriveSim L3 modality inventory CSV")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Default: <phase0>/results/audit_rds_modalities.csv",
    )
    args = ap.parse_args()

    ws = args.workspace.resolve()
    phase0 = Path(__file__).resolve().parents[1]
    out = args.out_csv or (phase0 / "results" / "audit_rds_modalities.csv")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    rds = ws / "Datasets/synthetic/RealDriveSim"
    if not rds.is_dir():
        print(f"ERROR: RealDriveSim root not found: {rds}", file=sys.stderr)
        return 1

    rows = rds_modality_inventory_rows(rds)
    if not rows:
        print("ERROR: no inventory rows", file=sys.stderr)
        return 1
    fieldnames = list(rows[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {out}")
    for r in rows:
        cdir = r.get("calibration_dirs") or "(none)"
        iz = " img_zip" if r.get("images_zip") else ""
        lz = " lbl_zip" if r.get("labels_2d_zip") else ""
        print(
            f"  {r['split']}: rgb_eff={r['n_rgb_files_effective']} "
            f"lbl_eff={r['n_label_files_effective']} lidar={r['n_lidar_files']} "
            f"calib={r['n_calib_files']}{iz}{lz}  [{cdir}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
