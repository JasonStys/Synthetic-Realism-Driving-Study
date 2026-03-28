#!/usr/bin/env python3
"""
Reproduce the HSV lighting audit (L1 / L2 / L3) using the same path rules as BTL export:
``resolve_coco_image_path`` from ``phase1_model_training/src/yolo_export.py``.

Writes ``audit_lighting_proxy.csv`` under ``--out-csv`` (default: phase0_data_prep/results).

Usage (repo root):

  python phase0_data_prep/scripts/audit_lighting_proxy.py --workspace .
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

_PHASE0_SCRIPTS = Path(__file__).resolve().parent
if str(_PHASE0_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_PHASE0_SCRIPTS))

from realdrivesim_layout import (  # noqa: E402
    RDS_SPLIT_SUFFIXES,
    effective_rgb_count,
    list_folder_image_paths,
    list_zip_image_members,
    load_rds_weather_reference_mix,
    modality_dir,
    rds_training_rgb_dir,
)
from src.yolo_export import resolve_coco_image_path  # noqa: E402

try:
    import cv2
except ImportError:
    print("ERROR: pip install opencv-python-headless", file=sys.stderr)
    raise SystemExit(1)


def _hsv_from_bgr(bgr: np.ndarray) -> tuple[float, float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = float(hsv[:, :, 2].mean()) / 255.0
    s = float(hsv[:, :, 1].mean()) / 255.0
    return v, s


def hsv_sample_from_dir(rgb_dir: Path, pattern: str, n: int, seed: int) -> tuple[list[float], list[float]]:
    files = sorted(rgb_dir.glob(pattern)) if rgb_dir.is_dir() else []
    if not files:
        return [], []
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(files), min(n, len(files)), replace=False)
    chosen = [files[i] for i in idx]
    vs, ss = [], []
    for p in chosen:
        bgr = cv2.imread(str(p))
        if bgr is not None:
            v, s = _hsv_from_bgr(bgr)
            vs.append(v)
            ss.append(s)
    return vs, ss


def _allocate_stratified(n_total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation: sum == n_total."""
    keys = list(RDS_SPLIT_SUFFIXES)
    w = np.array([max(0.0, float(weights.get(k, 0.0))) for k in keys], dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones(len(keys))
    w = w / w.sum()
    raw = n_total * w
    base = np.floor(raw).astype(int)
    rem = int(n_total - int(base.sum()))
    frac = raw - base
    for i in np.argsort(-frac)[:rem]:
        base[int(i)] += 1
    return {k: int(base[j]) for j, k in enumerate(keys)}


def hsv_sample_rds_stratified(
    rds_root: Path,
    n: int,
    seed: int,
    protocol_yaml: Path,
) -> tuple[list[float], list[float]]:
    """
    HSV samples across weather splits using YAML reference mix (clear majority, not 50/50).
    Reads RGB from extracted folders or from ``images__*.zip`` via imdecode.
    """
    ref = load_rds_weather_reference_mix(protocol_yaml)
    if not ref:
        ref = {k: 1.0 / len(RDS_SPLIT_SUFFIXES) for k in RDS_SPLIT_SUFFIXES}

    caps = {k: effective_rgb_count(rds_root, k) for k in RDS_SPLIT_SUFFIXES}
    if sum(caps.values()) < 1:
        return [], []

    alloc = _allocate_stratified(n, ref)
    for k in RDS_SPLIT_SUFFIXES:
        alloc[k] = min(alloc[k], caps[k])
    short = n - sum(alloc.values())
    if short > 0:
        # Fill from splits with spare capacity (prefer normal pool)
        order = (
            "normal_weather_sampled",
            "adverse_weather_batch_1",
            "adverse_weather_batch_2",
        )
        for _ in range(short):
            for suf in order:
                if alloc[suf] < caps[suf]:
                    alloc[suf] += 1
                    break

    rng = np.random.default_rng(seed)
    vs: list[float] = []
    ss: list[float] = []

    for suf in RDS_SPLIT_SUFFIXES:
        k_need = alloc.get(suf, 0)
        if k_need < 1:
            continue
        img_dir = modality_dir(rds_root, "images", suf)
        zpath = rds_root / f"images__{suf}.zip"
        folder_paths = list_folder_image_paths(img_dir)
        if len(folder_paths) >= k_need:
            pick = rng.choice(len(folder_paths), k_need, replace=False)
            for i in pick:
                bgr = cv2.imread(str(folder_paths[int(i)]))
                if bgr is not None:
                    v, s = _hsv_from_bgr(bgr)
                    vs.append(v)
                    ss.append(s)
            continue
        members = list_zip_image_members(zpath)
        if not members:
            continue
        pick = rng.choice(len(members), min(k_need, len(members)), replace=False)
        with zipfile.ZipFile(zpath, "r") as zf:
            for i in pick:
                data = zf.read(members[int(i)])
                arr = np.frombuffer(data, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    v, s = _hsv_from_bgr(bgr)
                    vs.append(v)
                    ss.append(s)

    return vs, ss


def hsv_sample_from_coco(coco_path: Path, img_root: Path, n: int, seed: int) -> tuple[list[float], list[float]]:
    if not coco_path.is_file():
        return [], []
    with open(coco_path, encoding="utf-8") as f:
        data = json.load(f)
    imgs = data.get("images", [])
    if not imgs:
        return [], []
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), min(n, len(imgs)), replace=False)
    chosen = [imgs[i] for i in idx]
    vs, ss = [], []
    for im in chosen:
        fn = im.get("file_name", "")
        p = resolve_coco_image_path(Path(img_root), fn)
        if not p.is_file():
            continue
        bgr = cv2.imread(str(p))
        if bgr is not None:
            v, s = _hsv_from_bgr(bgr)
            vs.append(v)
            ss.append(s)
    return vs, ss


def main() -> int:
    ap = argparse.ArgumentParser(description="HSV lighting proxy CSV for BTL audit")
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--n-sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Default: <phase0>/results/audit_lighting_proxy.csv",
    )
    ap.add_argument(
        "--rds-coco-only",
        action="store_true",
        help="Use COCO normal pool only for RealDriveSim (ignore weather stratification)",
    )
    args = ap.parse_args()

    ws = args.workspace.resolve()
    phase0 = Path(__file__).resolve().parents[1]
    proto = ws / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    out = args.out_csv or (phase0 / "results" / "audit_lighting_proxy.csv")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    urban = ws / "Datasets/synthetic/UrbanSyn"
    syn_root = ws / "Datasets/synthetic/Synscapes"
    rds_root = ws / "Datasets/synthetic/RealDriveSim"
    coco_syn = ws / "Datasets/cache/synscapes_train_coco.json"
    coco_rds = ws / "Datasets/cache/realdrivesim_train_coco.json"

    n, seed = args.n_sample, args.seed

    syn_v, syn_s = hsv_sample_from_coco(coco_syn, syn_root, n, seed)
    if not syn_v:
        syn_v, syn_s = hsv_sample_from_dir(syn_root / "img" / "rgb", "*.jpg", n, seed)
    if not syn_v:
        syn_v, syn_s = hsv_sample_from_dir(syn_root, "*.jpg", n, seed)

    urb_v, urb_s = hsv_sample_from_dir(urban / "rgb", "*.png", n, seed)

    if args.rds_coco_only:
        rds_v, rds_s = hsv_sample_from_coco(coco_rds, rds_root, n, seed)
        rds_label = "RealDriveSim (L3) COCO pool"
        if not rds_v:
            rds_v, rds_s = hsv_sample_from_dir(rds_training_rgb_dir(rds_root), "*.png", n, seed)
    else:
        rds_v, rds_s = hsv_sample_rds_stratified(rds_root, n, seed, proto)
        rds_label = "RealDriveSim (L3) stratified weather"
        if len(rds_v) < max(8, n // 4):
            rds_v, rds_s = hsv_sample_from_coco(coco_rds, rds_root, n, seed)
            rds_label = "RealDriveSim (L3) COCO pool (stratified fallback)"

    rows = []
    for name, vs, ss in (
        ("Synscapes (L1)", syn_v, syn_s),
        ("UrbanSyn (L2)", urb_v, urb_s),
        (rds_label, rds_v, rds_s),
    ):
        if vs:
            rows.append(
                {
                    "Dataset": name,
                    "n_sampled": len(vs),
                    "Mean V (brightness)": float(np.mean(vs)),
                    "Std V": float(np.std(vs)),
                    "Mean S (saturation)": float(np.mean(ss)),
                    "Std S": float(np.std(ss)),
                }
            )
        else:
            rows.append(
                {
                    "Dataset": name,
                    "n_sampled": 0,
                    "Mean V (brightness)": "",
                    "Std V": "",
                    "Mean S (saturation)": "",
                    "Std S": "",
                }
            )

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {out}")
    for r in rows:
        print(f"  {r['Dataset']}: n={r['n_sampled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
