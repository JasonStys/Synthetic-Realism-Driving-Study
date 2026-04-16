#!/usr/bin/env python3
"""
Rebuild forensic_master.json from individual *_forensic.json files.

Merges full `runs` (increment_history, per_increment, …) while preserving
narrative metadata (findings, validation_sets, bridge_note) when present.

Usage (from repo root):
    python phase1_model_training/scripts/rebuild_forensic_master.py \\
        --report-dir phase1_model_training/outputs/eval_reports/v2.0.0_forensic
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--report-dir",
        default="phase1_model_training/outputs/eval_reports/v2.0.0_forensic",
        type=str,
        help="Directory containing *_forensic.json + forensic_master.json",
    )
    args = ap.parse_args()

    report_dir = Path(args.report_dir).resolve()
    master_path = report_dir / "forensic_master.json"

    existing: dict = {}
    if master_path.is_file():
        existing = json.loads(master_path.read_text())

    runs: list[dict] = []
    for p in sorted(report_dir.glob("*_forensic.json")):
        if p.name == "forensic_master.json":
            continue
        runs.append(json.loads(p.read_text()))

    # Preserve documentation keys; drop stale aggregates that duplicate `runs`
    out: dict = {}
    for key in (
        "forensic_tag",
        "run_tag",
        "checkpoint_dataset",
        "eval_protocol",
        "eval_method",
        "bridge_note",
        "validation_sets",
        "findings",
    ):
        if key in existing:
            out[key] = existing[key]

    out["generated_utc"] = datetime.now(timezone.utc).isoformat()
    out["runs"] = runs

    master_path.write_text(json.dumps(out, indent=2))

    print(f"Merged {len(runs)} runs into {master_path}")
    print(f"{'Run':<22} {'Dataset':<12} {'mAP@100%':>9} {'Bridge%':>8}")
    print("-" * 54)
    for r in runs:
        print(
            f"{r['arch']}_{r['level']:<16} {r['dataset']:<12} "
            f"{r['mAP50_95_at_100pct']:9.4f} {str(r.get('efficiency_bridge_pct')):>8}"
        )


if __name__ == "__main__":
    main()
