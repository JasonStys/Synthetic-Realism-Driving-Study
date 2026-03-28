#!/usr/bin/env python3
"""
Empirical RealDriveSim weather split distribution (RGB counts, folder + zip)
vs YAML ``realdrivesim_l3.weather_reporting.reference_mix_fractions``.

Also records COCO train pool size (annotated images) for BTL — separate from raw RGB inventory.

Usage (repo root):

  python phase0_data_prep/scripts/audit_rds_weather_distribution.py --workspace .
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from realdrivesim_layout import rds_weather_distribution_rows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="RDS empirical vs reference weather mix CSV")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Default: <phase0>/results/audit_rds_weather_distribution.csv",
    )
    ap.add_argument(
        "--coco-cache",
        type=Path,
        default=Path("Datasets/cache/realdrivesim_train_coco.json"),
        help="COCO JSON for annotated train pool size",
    )
    args = ap.parse_args()

    ws = args.workspace.resolve()
    phase0 = Path(__file__).resolve().parents[1]
    out = args.out_csv or (phase0 / "results" / "audit_rds_weather_distribution.csv")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    rds = ws / "Datasets/synthetic/RealDriveSim"
    proto = ws / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    if not rds.is_dir():
        print(f"ERROR: {rds}", file=sys.stderr)
        return 1

    rows = rds_weather_distribution_rows(rds, proto)

    coco_p = (ws / args.coco_cache).resolve()
    n_coco = 0
    if coco_p.is_file():
        with open(coco_p, encoding="utf-8") as f:
            n_coco = len(json.load(f).get("images", []))

    rows.append(
        {
            "split": "coco_annotated_train_pool",
            "n_rgb_effective": n_coco,
            "empirical_fraction": "",
            "empirical_pct": "",
            "reference_fraction": "",
            "reference_pct": "",
            "note": "BTL detection stats use this COCO subset (normal sampled paths); raw RGB inventory can be larger",
        }
    )

    fieldnames = [
        "split",
        "n_rgb_effective",
        "empirical_fraction",
        "empirical_pct",
        "reference_fraction",
        "reference_pct",
        "note",
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {out}")
    for r in rows:
        if r["split"] == "coco_annotated_train_pool":
            print(f"  COCO annotated pool: {n_coco} images")
            continue
        print(
            f"  {r['split']}: empirical {r.get('empirical_pct', '')}% "
            f"ref {r.get('reference_pct', '')}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
