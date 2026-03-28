#!/usr/bin/env python3
"""
UrbanSyn (L2) — environmental distribution for the standardized BTL cohort (N = 7,539).

Important (internal validity):
  UrbanSyn **does not** ship per-image ``Clear`` / ``Fog`` / ``Haze`` strings in the public
  ``bbox2d/*.json`` schema (see HuggingFace README). There is no native ground-truth weather
  column to count.

This script therefore reports a **documented, reproducible proxy** for *participating media*
atmospheric effects using **global mean HSV** on each ``rgb/*.png`` frame (same family of
statistics as the lighting audit). The proxy partitions **mean saturation S** (after
OpenCV BGR→HSV, S in [0,1]) into three mutually exclusive bands:

  * **Fog**   — ``S < fog_haze_boundary`` (strong desaturation / scatter-dominant appearance)
  * **Haze**  — ``fog_haze_boundary <= S < haze_clear_boundary`` (intermediate aerosol haze)
  * **Clear** — ``S >= haze_clear_boundary`` (higher chroma / visibility-dominated appearance)

Thresholds default from ``phase1_model_training/configs/protocol_constants.yaml`` under
``urbansyn_l2.environment_proxy``. Override with ``--fog-haze-boundary`` /
``--haze-clear-boundary`` for sensitivity analysis.

Cohort definition matches BTL: sorted ``bbox2d_*.json`` ↔ ``rgb_*.png`` pairs, first **N**
images (N from ``volume.unified_image_count`` unless ``--n`` or ``--paths-txt``).

Outputs:
  ``phase0_data_prep/results/urbansyn_l2_environment_distribution.csv`` (default)

Usage (repo root):

  python phase0_data_prep/scripts/urbansyn_l2_environment_distribution.py --workspace .
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import yaml

try:
    import cv2
except ImportError:
    print("ERROR: pip install opencv-python-headless", file=sys.stderr)
    raise SystemExit(1)


def _load_btl_balance_module():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("btl_balance_hf_slice", here / "btl_balance_hf_slice.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load btl_balance_hf_slice.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_protocol(ws: Path) -> dict:
    yp = ws / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    if not yp.is_file():
        return {}
    with open(yp, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def rgb_mean_hsv(path: Path) -> tuple[float, float, float] | None:
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # OpenCV: H 0–179, S,V 0–255
    h_m = float(hsv[:, :, 0].mean()) / 179.0
    s_m = float(hsv[:, :, 1].mean()) / 255.0
    v_m = float(hsv[:, :, 2].mean()) / 255.0
    return h_m, s_m, v_m


def participating_media_label(
    s_mean: float,
    fog_haze: float,
    haze_clear: float,
) -> str:
    if s_mean < fog_haze:
        return "Fog"
    if s_mean < haze_clear:
        return "Haze"
    return "Clear"


def main() -> int:
    ap = argparse.ArgumentParser(description="UrbanSyn L2 Clear/Fog/Haze proxy distribution (N=7539 cohort)")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--urbansyn-root", type=Path, default=Path("Datasets/synthetic/UrbanSyn"))
    ap.add_argument("--n", type=int, default=0, help="Cohort size (0 = volume.unified_image_count from YAML)")
    ap.add_argument(
        "--paths-txt",
        type=Path,
        default=None,
        help="Optional: train_image_paths.txt from btl_balance_hf_slice (one rel/abs path per line)",
    )
    ap.add_argument("--fog-haze-boundary", type=float, default=None)
    ap.add_argument("--haze-clear-boundary", type=float, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-detail-csv", type=Path, default=None, help="Per-image HSV + label")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    proto = load_protocol(ws)
    n = args.n if args.n > 0 else int(proto.get("volume", {}).get("unified_image_count", 7539))

    u2 = proto.get("urbansyn_l2", {}) or {}
    env = u2.get("environment_proxy", {}) or {}
    fh = float(args.fog_haze_boundary if args.fog_haze_boundary is not None else env.get("fog_haze_boundary", 0.08))
    hc = float(args.haze_clear_boundary if args.haze_clear_boundary is not None else env.get("haze_clear_boundary", 0.14))
    if not (0.0 < fh < hc < 1.0):
        raise SystemExit(f"Require 0 < fog_haze_boundary < haze_clear_boundary < 1; got fh={fh}, hc={hc}")

    bal = _load_btl_balance_module()
    us_root = (ws / args.urbansyn_root).resolve() if not args.urbansyn_root.is_absolute() else args.urbansyn_root.resolve()

    if args.paths_txt is not None:
        pt = args.paths_txt.resolve()
        if not pt.is_file():
            raise SystemExit(f"paths file not found: {pt}")
        pairs: list[tuple[Path, Path]] = []
        for ln in pt.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            p = Path(ln)
            if not p.is_absolute():
                p = ws / p
            if not p.is_file():
                continue
            # derive bbox path: rgb_{idx}.png -> bbox2d_{idx}.json
            stem = p.stem.replace("rgb_", "", 1)
            jf = us_root / "bbox2d" / f"bbox2d_{stem}.json"
            if jf.is_file():
                pairs.append((p.resolve(), jf))
        pairs = pairs[:n]
    else:
        pairs_all = bal.urbansyn_sorted_pairs(us_root)
        if len(pairs_all) < n:
            raise SystemExit(f"Need at least {n} rgb/bbox pairs, found {len(pairs_all)}")
        pairs = pairs_all[:n]

    counts = {"Clear": 0, "Fog": 0, "Haze": 0}
    read_fail = 0
    detail_rows: list[dict] = []

    for im_path, _jf in pairs:
        t = rgb_mean_hsv(im_path)
        if t is None:
            read_fail += 1
            continue
        h_m, s_m, v_m = t
        lab = participating_media_label(s_m, fh, hc)
        counts[lab] += 1
        detail_rows.append(
            {
                "rgb_path": str(im_path),
                "mean_H_norm": round(h_m, 6),
                "mean_S": round(s_m, 6),
                "mean_V": round(v_m, 6),
                "participating_media_proxy": lab,
            }
        )

    total = sum(counts.values())
    phase0 = Path(__file__).resolve().parents[1]
    out = args.out_csv or (phase0 / "results" / "urbansyn_l2_environment_distribution.csv")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for name in ("Clear", "Fog", "Haze"):
        c = counts[name]
        pct = 100.0 * c / total if total else 0.0
        summary_rows.append(
            {
                "cohort": f"UrbanSyn_L2_first_{n}_pairs",
                "N_images": n,
                "N_classified": total,
                "N_read_fail": read_fail,
                "condition": name,
                "count": c,
                "percent_of_classified": round(pct, 4),
                "fog_haze_boundary_S": fh,
                "haze_clear_boundary_S": hc,
                "note": "HSV proxy; native weather labels not in bbox JSON",
            }
        )

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    if args.out_detail_csv and detail_rows:
        det = args.out_detail_csv.resolve()
        det.parent.mkdir(parents=True, exist_ok=True)
        with open(det, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            w.writeheader()
            w.writerows(detail_rows)

    print("UrbanSyn (L2) participating-media proxy (mean saturation S bands)")
    print(f"  Cohort: first {n} sorted rgb/bbox pairs under {us_root}")
    print(f"  Boundaries: Fog if S < {fh:.4f}; Haze if {fh:.4f} <= S < {hc:.4f}; Clear if S >= {hc:.4f}")
    print(f"  Classified: {total}  read_fail: {read_fail}")
    for name in ("Clear", "Fog", "Haze"):
        c = counts[name]
        pct = 100.0 * c / total if total else 0.0
        print(f"  {name:5s}: {c:5d}  ({pct:.2f}% of classified)")
    print(f"Wrote: {out}")
    if args.out_detail_csv:
        print(f"Detail: {args.out_detail_csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
