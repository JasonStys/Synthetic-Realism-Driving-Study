"""Rebuild forensic_master.json from the 12 individual forensic JSONs."""
import json
from datetime import datetime, timezone
from pathlib import Path

REPORT_DIR = Path("phase1_model_training/outputs/eval_reports/v2.0.0_forensic")
all_results = []
for p in sorted(REPORT_DIR.glob("*_forensic.json")):
    if p.name == "forensic_master.json":
        continue
    r = json.loads(p.read_text())
    all_results.append(r)

master = REPORT_DIR / "forensic_master.json"
m = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "forensic_tag":  "v2.0.0_forensic",
    "bridge_note":   "Bridge detection skips 0->10% step (FC reinit artifact). Starts from 10->20% transition.",
    "runs": all_results,
}
master.write_text(json.dumps(m, indent=2))

print("\n===== FORENSIC MASTER SUMMARY =====")
print(f"{'Run':<22} {'Dataset':<12} {'mAP@0%':>7} {'mAP@100%':>9} {'ROI':>8} {'Bridge%':>8} {'FinalLoc':>9}")
print("-" * 72)
for r in all_results:
    run_id   = f"{r['arch']}_{r['level']}"
    loc_str  = f"{r['final']['loc_ratio']:.2f}" if r.get("final") and r["final"].get("loc_ratio") else "  N/A"
    print(
        f"{run_id:<22} {r['dataset']:<12} "
        f"{r['mAP50_95_at_0pct']:7.4f} "
        f"{r['mAP50_95_at_100pct']:9.4f} "
        f"{r['informational_roi']:8.4f} "
        f"{str(r['efficiency_bridge_pct']):>8} "
        f"{loc_str:>9}"
    )
print(f"\nMaster written: {master}")
