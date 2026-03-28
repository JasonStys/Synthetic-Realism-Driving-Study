#!/usr/bin/env python3
"""
One-shot pipeline for **BTL research-ready datasets** (repo root):

1. Extract ``images__adverse_weather_batch_1.zip`` → ``rgb/`` if missing (COCO paths must exist on disk).
2. Build full RealDriveSim COCO from ``bounding_box_2d`` JSON (optional ``--skip-rds-coco-build`` if already done).
3. Run ``btl_balance_hf_slice.py`` → ``Datasets/cache/btl/hf_unified_7539``.

UrbanSyn is **exactly N = 7,539** pairs; its global median bbox area (~2k px²) cannot sit in the
±5 % band around the RDS protocol target (3,632 px²). The balance script therefore uses
``--no-median-hard-constraint`` so Syn/RDS subsets still optimise class+scale vs UrbanSyn; scale
gap is reported in ``balance_report.json`` (⚠ scale_gap) — same as your audit notebooks.

Usage:

  python phase0_data_prep/scripts/research_sets_bootstrap.py --workspace .

  python phase0_data_prep/scripts/research_sets_bootstrap.py --workspace . --skip-rds-coco-build
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main() -> int:
    ap = argparse.ArgumentParser(description="Bootstrap BTL research sets (extract + COCO + balance)")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--skip-rds-coco-build", action="store_true")
    ap.add_argument("--balance-trials", type=int, default=800)
    args = ap.parse_args()

    ws = args.workspace.resolve()
    scripts = ws / "phase0_data_prep" / "scripts"

    _run([sys.executable, str(scripts / "extract_rds_rgb_from_zips.py"), "--workspace", str(ws), "--batch1-only"], ws)

    if not args.skip_rds_coco_build:
        _run(
            [
                sys.executable,
                str(scripts / "build_realdrivesim_train_coco_full.py"),
                "--workspace",
                str(ws),
                "--out-json",
                str(ws / "Datasets/cache/realdrivesim_train_coco_full.json"),
            ],
            ws,
        )
        # Install as default cache + splits (same as manual workflow)
        import shutil

        cache = ws / "Datasets/cache"
        legacy = cache / "realdrivesim_train_coco_legacy_20k.json"
        cur = cache / "realdrivesim_train_coco.json"
        full = cache / "realdrivesim_train_coco_full.json"
        if cur.is_file() and not legacy.is_file():
            shutil.copy2(cur, legacy)
        shutil.copy2(full, cur)
        shutil.copy2(full, ws / "phase0_data_prep/scripts/splits/realdrivesim/train_coco.json")

    out_dir = ws / "Datasets/cache/btl/hf_unified_7539"
    _run(
        [
            sys.executable,
            str(scripts / "btl_balance_hf_slice.py"),
            "--workspace",
            str(ws),
            "--out-dir",
            str(out_dir),
            "--balance-trials",
            str(args.balance_trials),
            "--no-median-hard-constraint",
        ],
        ws,
    )

    print("\nDone. Unified cohorts:", out_dir)
    print("  urbansyn/ synscapes/ realdrivesim/  + balance_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
