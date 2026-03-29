#!/usr/bin/env python3
"""
Build three equal-volume BTL slices (~7.5k) with **class- AND scale-balanced**
Synscapes & RealDriveSim subsets vs the **UrbanSyn** 3-class reference cohort.

Selection objective (minimised per dataset):
    composite = JSD_class  +  λ_scale × JSD_scale  +  λ_median × |median_area − target| / target

  JSD_class  — Jensen–Shannon divergence of box class distribution {Car, Ped, Truck}
  JSD_scale  — JSD of log-binned bbox-area distribution (10 bins, 100–500k px²)
  median term — anchors global bbox-area **median** to ``protocol_constants.yaml`` ``scale.median_bbox_area_px2_target``
                (default 3632 px²) to reduce anchor / RPN scale bias in YOLO / Faster R-CNN.
  λ_scale    — ``--balance-lambda-scale`` (default 0.5)
  λ_median   — ``--balance-lambda-median`` (default 1.0; set 0 to disable)

**Median hard gate (BTL anchor alignment):** by default, only subsets whose global bbox-area
median satisfies ``|median − target| / target ≤ balance_slice_median_tolerance_pct`` (YAML,
default **5%**) are accepted. Rejection sampling over random subsets; increase
``--balance-trials`` if no feasible draw is found. Disable with ``--no-median-hard-constraint``.

1. UrbanSyn : deterministic sorted rgb↔bbox2d pairs, capped at N from protocol YAML.
2. Target distributions (class p + scale q): empirical over all 3-class boxes in that slice.
3. Synscapes / RealDriveSim: pool = COCO images with ≥1 mapped box + file on disk;
   run ``--balance-trials`` random draws of N, keep lowest composite score.

Writes HF-oriented artifacts under ``--out-dir``:

  <out>/synscapes/train_image_paths.txt
  <out>/synscapes/train_coco.json
  <out>/realdrivesim/...
  <out>/urbansyn/...
  <out>/balance_report.json        ← class JSD, scale JSD, composite, bbox stats
  <out>/prune_lists/*.txt          (optional; files to delete to free disk)

**Do not** delete data until you verify paths and backups.  Use ``--execute-prune``
only with ``--i-confirm-irreversible-data-loss``.

Usage (repo root):

  python phase0_data_prep/scripts/btl_balance_hf_slice.py \\
      --workspace . \\
      --urbansyn-root Datasets/synthetic/UrbanSyn \\
      --synscapes-coco Datasets/cache/synscapes_train_coco.json \\
      --synscapes-img-root Datasets/synthetic/Synscapes \\
      --rds-coco Datasets/cache/realdrivesim_train_coco.json \\
      --rds-img-root Datasets/synthetic/RealDriveSim \\
      --out-dir Datasets/cache/btl/hf_unified_7539 \\
      --balance-trials 1000 \\
      --balance-lambda-scale 0.5 \\
      --balance-lambda-median 1.0

Then set HF_PUSH_BTL_UNIFIED=1 and run hf_dataset_push.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

# phase1_model_training on path
_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

from src.class_mapping import CANONICAL_NAMES, map_label  # noqa: E402
from src.yolo_export import resolve_coco_image_path  # noqa: E402


def load_n_from_protocol(workspace: Path) -> int:
    yp = workspace / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    if not yp.is_file():
        return 7539
    with open(yp, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    return int(d["volume"]["unified_image_count"])


def load_protocol_median_target(workspace: Path) -> tuple[float, float]:
    """Return (median_bbox_area_px2_target, tolerance_pct) from protocol_constants.yaml."""
    yp = workspace / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    if not yp.is_file():
        return 3632.0, 15.0
    with open(yp, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    sc = d.get("scale", {})
    return (
        float(sc.get("median_bbox_area_px2_target", 3632)),
        float(sc.get("median_bbox_area_px2_tolerance_pct", 15.0)),
    )


def load_balance_slice_median_hard_rel(workspace: Path) -> float:
    """
    Max relative deviation |median - target| / target allowed for slice selection
    (e.g. 5% in YAML -> 0.05). Used as a hard filter on random subsets.
    """
    yp = workspace / "phase1_model_training" / "configs" / "protocol_constants.yaml"
    if not yp.is_file():
        return 0.05
    with open(yp, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    sc = d.get("scale", {})
    pct = float(sc.get("balance_slice_median_tolerance_pct", 5.0))
    return max(pct, 0.0) / 100.0


def median_relative_deviation(areas: list[float], target_px2: float) -> float:
    """Normalized |median(areas) − target| / target; 1.0 if no areas."""
    if not areas or target_px2 <= 0:
        return 1.0
    med = float(np.median(np.asarray(areas, dtype=np.float64)))
    return abs(med - target_px2) / target_px2


# Log-spaced bin edges for bbox area (px²): 100 … 500 000 in 10 bins.
_AREA_BINS = np.logspace(np.log10(100), np.log10(500_000), num=11)


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence between two non-negative vectors (auto-normalised)."""
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log((p + eps) / (m + eps))))
    kl_qm = float(np.sum(q * np.log((q + eps) / (m + eps))))
    return 0.5 * (kl_pm + kl_qm)


# Backwards-compat alias used in a few places below.
jsd_3 = jsd


def area_histogram(areas: list[float]) -> np.ndarray:
    """Log-binned bbox-area histogram (10 bins, 100–500k px²), normalised to sum=1."""
    h, _ = np.histogram(areas, bins=_AREA_BINS)
    h = h.astype(np.float64)
    return h / (h.sum() + 1e-12)


def load_urbansyn_bbox_json(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d if isinstance(d, list) else d.get("instances", d.get("annotations", []))


def urbansyn_sorted_pairs(root: Path) -> list[tuple[Path, Path]]:
    rgb_dir, bbox_dir = root / "rgb", root / "bbox2d"
    pairs: list[tuple[Path, Path]] = []
    for jf in sorted(bbox_dir.glob("bbox2d_*.json")):
        idx = jf.stem.replace("bbox2d_", "", 1)
        im = rgb_dir / f"rgb_{idx}.png"
        if im.is_file():
            pairs.append((im, jf))
    return pairs


def urbansyn_slice_stats(
    pairs: list[tuple[Path, Path]],
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Return (class_counts[3], scale_hist[10], all_areas)."""
    cnt = np.zeros(3, dtype=np.float64)
    all_areas: list[float] = []
    for _, jf in pairs:
        for o in load_urbansyn_bbox_json(jf):
            m = map_label("urbansyn", str(o.get("label", "")), drop_misc=True)
            if m is None:
                continue
            cnt[m.unified_id] += 1.0
            bb = o.get("bbox", {})
            bw = max(0.0, float(bb.get("xMax", 0)) - float(bb.get("xMin", 0)))
            bh = max(0.0, float(bb.get("yMax", 0)) - float(bb.get("yMin", 0)))
            a = bw * bh
            if a >= 1:
                all_areas.append(a)
    return cnt, area_histogram(all_areas), all_areas


def build_category_map(data: dict, dataset_key: str) -> dict[int, int]:
    m: dict[int, int] = {}
    for c in data.get("categories", []):
        cid = c["id"]
        ml = map_label(dataset_key, str(c.get("name", "")), drop_misc=True)
        if ml is not None:
            m[cid] = ml.unified_id
    return m


def coco_valid_pool(
    data: dict,
    img_root: Path,
    dkey: str,
) -> tuple[list[dict], dict[int, list[dict]], dict[int, int]]:
    cat_map = build_category_map(data, dkey)
    if not cat_map:
        raise SystemExit(f"No 3-class categories mapped for {dkey}")

    ann_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        cid = ann.get("category_id")
        if cid in cat_map and "bbox" in ann and len(ann["bbox"]) == 4:
            ann_by_img[ann["image_id"]].append(ann)

    pool: list[dict] = []
    for im in data.get("images", []):
        iid = im["id"]
        if not ann_by_img.get(iid):
            continue
        fn = im.get("file_name", "")
        p = resolve_coco_image_path(img_root, fn)
        if not p.is_file():
            continue
        pool.append(im)
    return pool, ann_by_img, cat_map


def selection_histogram(
    images: list[dict],
    ann_by_img: dict[int, list[dict]],
    cat_map: dict[int, int],
) -> np.ndarray:
    h = np.zeros(3, dtype=np.float64)
    for im in images:
        for ann in ann_by_img.get(im["id"], []):
            uid = cat_map.get(ann["category_id"])
            if uid is not None:
                h[uid] += 1.0
    return h


def selection_areas(
    images: list[dict],
    ann_by_img: dict[int, list[dict]],
    cat_map: dict[int, int],
) -> list[float]:
    areas: list[float] = []
    for im in images:
        for ann in ann_by_img.get(im["id"], []):
            if cat_map.get(ann["category_id"]) is None:
                continue
            bb = ann.get("bbox", [])
            if len(bb) == 4:
                a = float(bb[2]) * float(bb[3])
                if a >= 1:
                    areas.append(a)
    return areas


def best_random_subset(
    pool: list[dict],
    ann_by_img: dict[int, list[dict]],
    cat_map: dict[int, int],
    target_p: np.ndarray,        # class distribution (3,)
    target_q: np.ndarray,        # scale distribution (10,)
    n: int,
    trials: int,
    base_seed: int,
    lambda_scale: float = 0.5,
    *,
    target_median_px2: float = 3632.0,
    lambda_median: float = 0.0,
    median_hard_max_rel: float | None = None,
) -> tuple[list[dict], float, float, float, float, int]:
    """Return (best_selection, composite, jsd_class, jsd_scale, median_rel_err, trial_index).

    If ``median_hard_max_rel`` is set (e.g. 0.05 for ±5%%), reject subsets whose global
    median bbox area deviates more than that fraction from ``target_median_px2``.
    """
    if len(pool) < n:
        raise SystemExit(f"Pool size {len(pool)} < required N={n}")
    target_p = np.asarray(target_p, dtype=np.float64)
    target_p = target_p / (target_p.sum() + 1e-12)
    target_q = np.asarray(target_q, dtype=np.float64)

    best_composite = float("inf")
    best_jsd_class = float("inf")
    best_jsd_scale = float("inf")
    best_median_rel = float("inf")
    best_sel: list[dict] = []
    best_trial = -1
    idxs = list(range(len(pool)))

    for t in range(trials):
        rng = random.Random(base_seed + t)
        rng.shuffle(idxs)
        sel = [pool[i] for i in idxs[:n]]

        h = selection_histogram(sel, ann_by_img, cat_map)
        if h.sum() < 1:
            continue
        jc = jsd(h / h.sum(), target_p)

        areas = selection_areas(sel, ann_by_img, cat_map)
        js = jsd(area_histogram(areas), target_q) if areas else 1.0
        jm = median_relative_deviation(areas, target_median_px2)
        if median_hard_max_rel is not None and jm > median_hard_max_rel + 1e-12:
            continue

        composite = jc + lambda_scale * js + lambda_median * jm
        if composite < best_composite:
            best_composite = composite
            best_jsd_class = jc
            best_jsd_scale = js
            best_median_rel = jm
            best_sel = sel
            best_trial = t

    if not best_sel:
        msg = (
            "No random subset satisfied constraints (check COCO / disk paths). "
            "If median hard gate is on: increase --balance-trials, expand image pool, "
            "or use --no-median-hard-constraint / --median-hard-tolerance-pct."
        )
        raise SystemExit(msg)
    return best_sel, best_composite, best_jsd_class, best_jsd_scale, best_median_rel, best_trial


def best_urbansyn_pairs(
    pairs_all: list[tuple[Path, Path]],
    ref_slice_pairs: list[tuple[Path, Path]],
    n: int,
    trials: int,
    base_seed: int,
    lambda_scale: float,
    target_median_px2: float,
    lambda_median: float,
    median_hard_max_rel: float | None = None,
) -> tuple[list[tuple[Path, Path]], float, float, float, float, int]:
    """
    Select n rgb/bbox pairs from pairs_all when |pool| > n; otherwise return the full list.
    Minimises the same composite as Syn/RDS vs the **reference** UrbanSyn class+scale histograms
    from ref_slice_pairs (canonical first-n slice) plus median alignment to target_median_px2.
    """
    h_ref, q_ref, _ = urbansyn_slice_stats(ref_slice_pairs)
    if h_ref.sum() < 1:
        raise SystemExit("UrbanSyn reference slice has no 3-class boxes.")
    target_p = h_ref / (h_ref.sum() + 1e-12)

    if len(pairs_all) < n:
        raise SystemExit(f"UrbanSyn: need pool size >= {n}, got {len(pairs_all)}")
    if len(pairs_all) == n:
        sel = pairs_all
        h, q, areas = urbansyn_slice_stats(sel)
        jc = jsd(h / h.sum(), target_p)
        js = jsd(q, q_ref)
        jm = median_relative_deviation(areas, target_median_px2)
        if median_hard_max_rel is not None and jm > median_hard_max_rel + 1e-12:
            raise SystemExit(
                f"UrbanSyn: fixed pool of {n} pairs cannot satisfy median within "
                f"{median_hard_max_rel*100:.2f}% of target {target_median_px2:.1f} px² "
                f"(median_rel_err={jm:.4f}). Add more rgb/bbox pairs or relax the hard gate."
            )
        comp = jc + lambda_scale * js + lambda_median * jm
        return sel, comp, jc, js, jm, 0

    best_composite = float("inf")
    best_jsd_class = float("inf")
    best_jsd_scale = float("inf")
    best_median_rel = float("inf")
    best_sel: list[tuple[Path, Path]] = []
    best_trial = -1
    idxs = list(range(len(pairs_all)))

    for t in range(trials):
        rng = random.Random(base_seed + t)
        rng.shuffle(idxs)
        sel = [pairs_all[i] for i in idxs[:n]]
        h, q, areas = urbansyn_slice_stats(sel)
        if h.sum() < 1:
            continue
        jc = jsd(h / h.sum(), target_p)
        js = jsd(q, q_ref)
        jm = median_relative_deviation(areas, target_median_px2)
        if median_hard_max_rel is not None and jm > median_hard_max_rel + 1e-12:
            continue
        composite = jc + lambda_scale * js + lambda_median * jm
        if composite < best_composite:
            best_composite = composite
            best_jsd_class = jc
            best_jsd_scale = js
            best_median_rel = jm
            best_sel = sel
            best_trial = t

    if not best_sel:
        raise SystemExit(
            "UrbanSyn: no subset satisfied constraints (check labels). "
            "Increase --balance-trials, expand pair pool, or relax median hard gate."
        )
    return best_sel, best_composite, best_jsd_class, best_jsd_scale, best_median_rel, best_trial


def path_relative_to_workspace(path: Path, workspace: Path) -> str:
    path = path.resolve()
    workspace = workspace.resolve()
    try:
        return path.relative_to(workspace).as_posix()
    except ValueError:
        return path.as_posix()


def write_paths_txt(paths: list[Path], workspace: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [path_relative_to_workspace(p, workspace) + "\n" for p in paths]
    out.write_text("".join(lines), encoding="utf-8")


def write_subset_coco(
    full: dict,
    selected: list[dict],
    ann_by_img: dict[int, list[dict]],
    cat_map: dict[int, int],
    out: Path,
) -> None:
    ids = {im["id"] for im in selected}
    new_images = [im for im in full.get("images", []) if im["id"] in ids]
    new_anns = []
    for ann in full.get("annotations", []):
        if ann["image_id"] not in ids:
            continue
        if ann.get("category_id") not in cat_map:
            continue
        new_anns.append(ann)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": new_images,
        "annotations": new_anns,
        "categories": full.get("categories", []),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def urbansyn_to_coco(
    pairs: list[tuple[Path, Path]],
) -> dict:
    """Minimal COCO dict (3-class ids 0..2) for HF uploader basename lookup."""
    import cv2

    images = []
    annotations = []
    cat_json = [
        {"id": 0, "name": "Car", "supercategory": "vehicle"},
        {"id": 1, "name": "Pedestrian", "supercategory": "person"},
        {"id": 2, "name": "Truck", "supercategory": "vehicle"},
    ]
    ann_id = 1
    img_id = 0
    for im_path, jf in pairs:
        img = cv2.imread(str(im_path))
        if img is None:
            raise SystemExit(f"UrbanSyn: cannot read image (fix or exclude): {im_path}")
        h, w = img.shape[:2]
        img_id += 1
        images.append(
            {
                "id": img_id,
                "file_name": im_path.name,
                "width": w,
                "height": h,
            }
        )
        for o in load_urbansyn_bbox_json(jf):
            m = map_label("urbansyn", str(o.get("label", "")), drop_misc=True)
            if m is None:
                continue
            bb = o.get("bbox", {})
            x1 = float(bb.get("xMin", 0))
            y1 = float(bb.get("yMin", 0))
            x2 = float(bb.get("xMax", 0))
            y2 = float(bb.get("yMax", 0))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw < 1 or bh < 1:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(m.unified_id),
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return {"images": images, "annotations": annotations, "categories": cat_json}


def write_prune_list(img_root: Path, keep: set[Path], out: Path, exts: tuple[str, ...]) -> int:
    """List files under img_root not in keep (resolved paths)."""
    keep_r = {p.resolve() for p in keep}
    excess: list[str] = []
    for ext in exts:
        for p in img_root.rglob(f"*{ext}"):
            if not p.is_file():
                continue
            if p.resolve() not in keep_r:
                excess.append(str(p.resolve()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(excess) + ("\n" if excess else ""), encoding="utf-8")
    return len(excess)


def execute_prune(list_path: Path, confirm: bool) -> None:
    if not confirm:
        raise SystemExit("Refusing prune without --i-confirm-irreversible-data-loss")
    lines = [ln.strip() for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        Path(ln).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="BTL 7.5k balanced slices + HF artifacts")
    ap.add_argument("--workspace", type=Path, default=Path("."), help="Repo root (for relative paths)")
    ap.add_argument("--n", type=int, default=0, help="Target count (0 = read protocol_constants.yaml)")
    ap.add_argument("--urbansyn-root", type=Path, default=Path("Datasets/synthetic/UrbanSyn"))
    ap.add_argument("--synscapes-coco", type=Path, default=Path("Datasets/cache/synscapes_train_coco.json"))
    ap.add_argument("--synscapes-img-root", type=Path, default=Path("Datasets/synthetic/Synscapes"))
    ap.add_argument("--rds-coco", type=Path, default=Path("Datasets/cache/realdrivesim_train_coco_full.json"))
    ap.add_argument("--rds-img-root", type=Path, default=Path("Datasets/synthetic/RealDriveSim"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--balance-trials", type=int, default=1000,
                    help="Random subset draws per dataset (more = better minimum, slower)")
    ap.add_argument("--balance-lambda-scale", type=float, default=0.5,
                    help="Weight of scale-JSD in composite score (0 = class-only)")
    ap.add_argument(
        "--balance-lambda-median",
        type=float,
        default=1.0,
        help="Weight of |median bbox area − protocol target| / target (0 = ignore median)",
    )
    ap.add_argument(
        "--median-target-px2",
        type=float,
        default=0.0,
        help="Override protocol median target (0 = read protocol_constants.yaml)",
    )
    ap.add_argument(
        "--no-median-hard-constraint",
        action="store_true",
        help="Do not require subset median within balance_slice_median_tolerance_pct of target",
    )
    ap.add_argument(
        "--median-hard-tolerance-pct",
        type=float,
        default=None,
        help="Override YAML median hard gate (e.g. 5.0 for ±5%%); ignored if --no-median-hard-constraint",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-prune-lists", action="store_true", help="Write txt lists of non-kept images")
    ap.add_argument("--execute-prune", action="store_true", help="Actually delete files listed in prune lists")
    ap.add_argument(
        "--i-confirm-irreversible-data-loss",
        action="store_true",
        help="Required with --execute-prune",
    )
    args = ap.parse_args()

    ws = args.workspace.resolve()
    n = args.n if args.n > 0 else load_n_from_protocol(ws)

    us_root = (ws / args.urbansyn_root).resolve() if not args.urbansyn_root.is_absolute() else args.urbansyn_root.resolve()
    pairs_all = urbansyn_sorted_pairs(us_root)
    if len(pairs_all) < n:
        raise SystemExit(f"UrbanSyn: need {n} pairs, found {len(pairs_all)}")

    med_t, tol_pct = load_protocol_median_target(ws)
    if args.median_target_px2 > 0:
        med_t = float(args.median_target_px2)
    lam_m = float(args.balance_lambda_median)
    lam = args.balance_lambda_scale

    if args.no_median_hard_constraint:
        median_hard_max_rel: float | None = None
    elif args.median_hard_tolerance_pct is not None:
        median_hard_max_rel = max(float(args.median_hard_tolerance_pct), 0.0) / 100.0
    else:
        median_hard_max_rel = load_balance_slice_median_hard_rel(ws)

    ref_pairs = pairs_all[:n]
    pairs, comp_u, jsd_cls_u, jsd_scl_u, jmed_u, trial_u = best_urbansyn_pairs(
        pairs_all,
        ref_pairs,
        n,
        args.balance_trials,
        args.seed + 50_000,
        lam,
        med_t,
        lam_m,
        median_hard_max_rel=median_hard_max_rel,
    )

    h_u, target_q, areas_u = urbansyn_slice_stats(pairs)
    if h_u.sum() < 1:
        raise SystemExit("UrbanSyn slice has no 3-class boxes — check labels / mapping.")
    target_p = h_u / h_u.sum()

    syn_coco_p = (ws / args.synscapes_coco).resolve()
    syn_img = (ws / args.synscapes_img_root).resolve()
    rds_coco_p = (ws / args.rds_coco).resolve()
    rds_img = (ws / args.rds_img_root).resolve()

    with open(syn_coco_p, encoding="utf-8") as f:
        syn_full = json.load(f)
    with open(rds_coco_p, encoding="utf-8") as f:
        rds_full = json.load(f)

    pool_s, ann_s, cm_s = coco_valid_pool(syn_full, syn_img, "synscapes")
    pool_r, ann_r, cm_r = coco_valid_pool(rds_full, rds_img, "realdrivesim")

    sel_s, comp_s, jsd_cls_s, jsd_scl_s, jmed_s, trial_s = best_random_subset(
        pool_s,
        ann_s,
        cm_s,
        target_p,
        target_q,
        n,
        args.balance_trials,
        args.seed,
        lam,
        target_median_px2=med_t,
        lambda_median=lam_m,
        median_hard_max_rel=median_hard_max_rel,
    )

    # RDS: adverse-priority sampling — protocol requires prioritising all available
    # adverse weather frames (batch_1 + batch_2) and supplementing with normal weather.
    _adverse_keywords = ("adverse_weather_batch_1", "adverse_weather_batch_2")
    pool_r_adverse = [im for im in pool_r if any(k in im.get("file_name", "") for k in _adverse_keywords)]
    pool_r_normal  = [im for im in pool_r if not any(k in im.get("file_name", "") for k in _adverse_keywords)]
    n_adverse = len(pool_r_adverse)
    n_normal_needed = max(0, n - n_adverse)
    print(f"  RDS adverse-priority: {n_adverse} adverse locked + {n_normal_needed} normal to sample "
          f"(pool_normal={len(pool_r_normal)}, target={n})")

    if n_normal_needed > 0:
        sel_r_normal, comp_r, jsd_cls_r, jsd_scl_r, jmed_r, trial_r = best_random_subset(
            pool_r_normal,
            ann_r,
            cm_r,
            target_p,
            target_q,
            n_normal_needed,
            args.balance_trials,
            args.seed + 10_000,
            lam,
            target_median_px2=med_t,
            lambda_median=lam_m,
            median_hard_max_rel=median_hard_max_rel,
        )
        sel_r = pool_r_adverse + sel_r_normal
    else:
        # Adverse pool alone meets or exceeds n — subsample to exactly n
        sel_r, comp_r, jsd_cls_r, jsd_scl_r, jmed_r, trial_r = best_random_subset(
            pool_r_adverse,
            ann_r,
            cm_r,
            target_p,
            target_q,
            n,
            args.balance_trials,
            args.seed + 10_000,
            lam,
            target_median_px2=med_t,
            lambda_median=lam_m,
            median_hard_max_rel=median_hard_max_rel,
        )

    # Baseline: first shuffle only (for reporting improvement over random)
    rng0 = random.Random(args.seed)
    idx0 = list(range(len(pool_s)))
    rng0.shuffle(idx0)
    base_s = [pool_s[i] for i in idx0[:n]]
    pb = selection_histogram(base_s, ann_s, cm_s)
    pb = pb / (pb.sum() + 1e-12)
    jsd_base_cls = jsd(pb, target_p)
    areas_base = selection_areas(base_s, ann_s, cm_s)
    jsd_base_scl = jsd(area_histogram(areas_base), target_q) if areas_base else 1.0
    jmed_base = median_relative_deviation(areas_base, med_t)
    comp_base = jsd_base_cls + lam * jsd_base_scl + lam_m * jmed_base

    out = (ws / args.out_dir).resolve() if not args.out_dir.is_absolute() else args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    paths_u = [p[0] for p in pairs]
    paths_s = [resolve_coco_image_path(syn_img, im.get("file_name", "")) for im in sel_s]
    paths_r = [resolve_coco_image_path(rds_img, im.get("file_name", "")) for im in sel_r]

    write_paths_txt(paths_u, ws, out / "urbansyn" / "train_image_paths.txt")
    write_paths_txt(paths_s, ws, out / "synscapes" / "train_image_paths.txt")
    write_paths_txt(paths_r, ws, out / "realdrivesim" / "train_image_paths.txt")

    write_subset_coco(syn_full, sel_s, ann_s, cm_s, out / "synscapes" / "train_coco.json")
    write_subset_coco(rds_full, sel_r, ann_r, cm_r, out / "realdrivesim" / "train_coco.json")

    coco_u = urbansyn_to_coco(pairs)
    with open(out / "urbansyn" / "train_coco.json", "w", encoding="utf-8") as f:
        json.dump(coco_u, f)

    h_s = selection_histogram(sel_s, ann_s, cm_s)
    h_r = selection_histogram(sel_r, ann_r, cm_r)
    areas_s = selection_areas(sel_s, ann_s, cm_s)
    areas_r = selection_areas(sel_r, ann_r, cm_r)

    def bbox_stats(areas: list[float]) -> dict:
        if not areas:
            return {}
        a = np.array(areas, dtype=np.float64)
        return {
            "count": int(len(a)),
            "median_px2": float(np.median(a)),
            "mean_px2": float(np.mean(a)),
            "p25_px2": float(np.percentile(a, 25)),
            "p75_px2": float(np.percentile(a, 75)),
        }

    def scale_gap_flag(median: float) -> bool:
        return abs(median - med_t) / med_t > tol_pct / 100.0

    med_u = float(np.median(areas_u)) if areas_u else 0.0
    med_s = float(np.median(areas_s)) if areas_s else 0.0
    med_r = float(np.median(areas_r)) if areas_r else 0.0

    report = {
        "n": n,
        "objective": {
            "lambda_scale": lam,
            "lambda_median": lam_m,
            "median_hard_max_relative": median_hard_max_rel,
            "formula": (
                "composite = JSD_class + lambda_scale * JSD_scale + lambda_median * |median_area - target| / target"
            ),
        },
        "target_p_car_ped_truck": target_p.tolist(),
        "target_q_scale_hist_10bins": target_q.tolist(),
        "target_names": list(CANONICAL_NAMES),
        "protocol_median_bbox_area_px2": med_t,
        "scale_gap_tolerance_pct": tol_pct,
        "urbansyn": {
            "pool_pairs": len(pairs_all),
            "pairs": len(pairs),
            "best_trial": trial_u,
            "composite_score": comp_u,
            "jsd_class_vs_ref_slice": jsd_cls_u,
            "jsd_scale_vs_ref_slice": jsd_scl_u,
            "median_rel_err_vs_target": jmed_u,
            "box_counts": h_u.tolist(),
            "p_hat": target_p.tolist(),
            "bbox_stats": bbox_stats(areas_u),
            "scale_gap_flagged": scale_gap_flag(med_u),
            "boxes_per_image_mean": round(float(h_u.sum()) / max(1, len(pairs)), 2),
        },
        "synscapes": {
            "pool": len(pool_s),
            "best_trial": trial_s,
            "composite_score": comp_s,
            "jsd_class_vs_urbansyn": jsd_cls_s,
            "jsd_scale_vs_urbansyn": jsd_scl_s,
            "median_rel_err_vs_target": jmed_s,
            "composite_baseline_single_shuffle": comp_base,
            "jsd_class_baseline": jsd_base_cls,
            "jsd_scale_baseline": jsd_base_scl,
            "box_counts": h_s.tolist(),
            "p_hat": (h_s / (h_s.sum() + 1e-12)).tolist(),
            "bbox_stats": bbox_stats(areas_s),
            "scale_gap_flagged": scale_gap_flag(med_s),
            "boxes_per_image_mean": round(float(h_s.sum()) / max(1, n), 2),
        },
        "realdrivesim": {
            "pool": len(pool_r),
            "best_trial": trial_r,
            "composite_score": comp_r,
            "jsd_class_vs_urbansyn": jsd_cls_r,
            "jsd_scale_vs_urbansyn": jsd_scl_r,
            "median_rel_err_vs_target": jmed_r,
            "box_counts": h_r.tolist(),
            "p_hat": (h_r / (h_r.sum() + 1e-12)).tolist(),
            "bbox_stats": bbox_stats(areas_r),
            "scale_gap_flagged": scale_gap_flag(med_r),
            "boxes_per_image_mean": round(float(h_r.sum()) / max(1, n), 2),
        },
        "balance_trials": args.balance_trials,
        "note": (
            "composite adds a median-area term vs protocol target to reduce anchor/RPN scale bias. "
            "UrbanSyn subset (when pool > N) is optimised vs the first-N reference slice class+scale "
            "while pulling medians toward the protocol target. "
            "scale_gap_flagged = True if median bbox area deviates beyond tolerance from protocol target."
        ),
    }
    (out / "balance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Manifest CSVs (optional compatibility with export_coco_yolo.py)
    for name, plist in (
        ("synscapes", paths_s),
        ("realdrivesim", paths_r),
        ("urbansyn", paths_u),
    ):
        mf = out / name / f"manifest_{name}_n{n}_seed_balanced.csv"
        mf.parent.mkdir(parents=True, exist_ok=True)
        with open(mf, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "abs_path"])
            for p in plist:
                w.writerow([p.name, str(p)])

    print("=== BTL unified HF slice ===")
    hard_s = "OFF" if median_hard_max_rel is None else f"±{median_hard_max_rel*100:.2f}% median"
    print(
        f"N = {n}   trials = {args.balance_trials}   λ_scale = {lam}   λ_median = {lam_m}   "
        f"median_target = {med_t:.0f} px²   hard_gate = {hard_s}"
    )
    print(f"Target class p (Car/Ped/Truck): {np.round(target_p, 4)}")
    print(
        f"UrbanSyn pool={len(pairs_all)}  composite={comp_u:.5f} (class={jsd_cls_u:.5f} scale={jsd_scl_u:.5f} "
        f"median_rel={jmed_u:.4f})  trial={trial_u}  median_bbox={med_u:.0f}px²  "
        f"boxes/img: {report['urbansyn']['boxes_per_image_mean']}"
        + ("  ⚠ scale_gap" if scale_gap_flag(med_u) else "")
    )
    print(
        f"Synscapes pool={len(pool_s)}"
        f"  composite={comp_s:.5f} (class={jsd_cls_s:.5f} scale={jsd_scl_s:.5f} median_rel={jmed_s:.4f})"
        f"  baseline_composite≈{comp_base:.5f}"
        f"  trial={trial_s}"
        f"  median_bbox={med_s:.0f}px²"
        + ("  ⚠ scale_gap" if scale_gap_flag(med_s) else "")
    )
    print(
        f"RealDriveSim pool={len(pool_r)}"
        f"  composite={comp_r:.5f} (class={jsd_cls_r:.5f} scale={jsd_scl_r:.5f} median_rel={jmed_r:.4f})"
        f"  trial={trial_r}"
        f"  median_bbox={med_r:.0f}px²"
        + ("  ⚠ scale_gap" if scale_gap_flag(med_r) else "")
    )
    print("Wrote:", out)

    if args.write_prune_lists or args.execute_prune:
        pl_dir = out / "prune_lists"
        exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
        ns = write_prune_list(syn_img, set(paths_s), pl_dir / "synscapes_not_kept.txt", exts)
        nr = write_prune_list(rds_img, set(paths_r), pl_dir / "realdrivesim_not_kept.txt", exts)
        nu = write_prune_list(us_root / "rgb", set(paths_u), pl_dir / "urbansyn_rgb_not_kept.txt", (".png",))
        # bbox JSONs without a kept rgb twin
        keep_idx = {p.stem.replace("rgb_", "", 1) for p in paths_u}
        bbox_excess = []
        for jf in (us_root / "bbox2d").glob("bbox2d_*.json"):
            idx = jf.stem.replace("bbox2d_", "", 1)
            if idx not in keep_idx:
                bbox_excess.append(str(jf.resolve()))
        (pl_dir / "urbansyn_bbox2d_not_kept.txt").write_text(
            "\n".join(bbox_excess) + ("\n" if bbox_excess else ""), encoding="utf-8"
        )
        print(
            f"Prune lists: syn +{ns}  rds +{nr}  urban rgb +{nu}  urban bbox +{len(bbox_excess)}"
            + ("  (review before deleting)" if not args.execute_prune else "")
        )

    if args.execute_prune:
        pl_dir = out / "prune_lists"
        for fn in (
            "synscapes_not_kept.txt",
            "realdrivesim_not_kept.txt",
            "urbansyn_rgb_not_kept.txt",
            "urbansyn_bbox2d_not_kept.txt",
        ):
            p = pl_dir / fn
            if p.is_file() and p.stat().st_size > 0:
                execute_prune(p, args.i_confirm_irreversible_data_loss)
        print("Prune executed (files removed).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
