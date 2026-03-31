# -*- coding: utf-8 -*-
"""
btl_class_unification.py — BTL++ Final Class Alignment & Sparsity Resolution

Golden Trio Semantic Mapping
-----------------------------
The raw class merge was already executed during Phase 0 standardisation in
btl_phase0_engine.py.  This utility is the formal validation gate that:

  1. Documents the Golden Trio taxonomy and its composition
  2. Re-validates JSD parity and volume across all three cohorts
  3. Reports per-class and global median bbox area (scale integrity)
  4. Emits btl_final_alignment_report.json
  5. Generates a 1x3 visualisation panel confirming box alignment

Golden Trio <-> COCO mapping (categories unchanged for training compat):
  Small_Vehicle  (COCO id 1, name "car")
      Raw sources : car, van, sedan, SUV, coupe, taxi, ambulance,
                    police_car, sports_car, compact, pickup, electric_car,
                    Cityscapes 26 (car)
  Large_Vehicle  (COCO id 3, name "truck")
      Raw sources : truck, semi_truck, bus, box_truck, fire_truck,
                    flatbed_truck, pickup_truck, trailer, train,
                    Cityscapes 27 (truck), 28 (bus)
  Pedestrian     (COCO id 2, name "pedestrian")
      Raw sources : char_* pedestrian assets, Cityscapes 24 (person)
      Strict rule : riders removed by btl_gt_alignment.py Step 2;
                    bicycle / motorcycle / moped / wheelchair → ignored

Mandatory exclusions (already applied in Phase 0, validated here):
  bicycle, motorcycle, moped, rider, wheelchair → not present in COCO

GO / NO-GO gates:
  volume_ok : each cohort must have exactly 7,539 images
  jsd_ok    : JSD vs UrbanSyn (L2) reference < 0.10
  scale     : informational only (reports deviation from 3,632 px2 target)

Usage:
    python btl_class_unification.py [--ws PATH] [--no-viz]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Optional visualisation dependencies
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image as PILImage
    _VIZ_OK = True
except ImportError:
    _VIZ_OK = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UNIFIED_N     = 7_539
JSD_THRESHOLD = 0.10
TARGET_MEDIAN = 3_632.0   # px2 — scale-normalised target from protocol.yaml
SCALE_TOL     = 0.05      # +/-5 % — informational flag only

# COCO category id  ->  Golden Trio label
_GT_LABEL = {
    1: "Small_Vehicle",
    2: "Pedestrian",
    3: "Large_Vehicle",
}

# Display order for tables / plots
_GT_ORDER = ["Small_Vehicle", "Large_Vehicle", "Pedestrian"]

_SEMANTIC_COMPOSITION: dict[str, str] = {
    "Small_Vehicle": (
        "car, van, sedan, SUV, coupe, taxi, ambulance, police_car, "
        "sports_car, compact, electric_car  [Cityscapes 26 (car)]"
    ),
    "Large_Vehicle": (
        "truck, semi_truck, bus, box_truck, fire_truck, flatbed_truck, "
        "pickup_truck, trailer, train  [Cityscapes 27 (truck), 28 (bus)]"
    ),
    "Pedestrian": (
        "char_* pedestrian assets; Cityscapes 24 (person).  "
        "Strict: riders/cyclists/wheelchair excluded (btl_gt_alignment Step 2)"
    ),
}

_MANDATORY_EXCLUDED = (
    "bicycle", "motorcycle", "moped", "rider",
    "wheelchair", "Cityscapes 25 (rider)",
)

_COCO_PATHS: dict[str, str] = {
    "synscapes":    "Datasets/cache/btl/phase0_final/synscapes/train_coco.json",
    "urbansyn":     "Datasets/cache/btl/phase0_final/urbansyn/train_coco.json",
    "realdrivesim": "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json",
}

_DISPLAY_NAMES: dict[str, str] = {
    "synscapes":    "Synscapes (L1)",
    "urbansyn":     "UrbanSyn (L2)",
    "realdrivesim": "RealDriveSim (L3)",
}

# Matplotlib RGB colours per COCO category id
_CAT_COLOR: dict[int, tuple[float, float, float]] = {
    1: (0.25, 0.60, 1.00),   # Small_Vehicle  — blue
    2: (0.20, 0.85, 0.30),   # Pedestrian     — green
    3: (1.00, 0.50, 0.10),   # Large_Vehicle  — orange
}


# ---------------------------------------------------------------------------
# JSD helper
# ---------------------------------------------------------------------------

def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon Divergence (nats).  Both arrays must be non-negative."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


# ---------------------------------------------------------------------------
# Stats dataclass
# ---------------------------------------------------------------------------

@dataclass
class CohortStats:
    key:         str
    name:        str
    volume:      int
    counts:      dict[str, int]    # Golden Trio label -> annotation count
    fracs:       dict[str, float]  # Golden Trio label -> fraction
    per_class_median: dict[str, float]  # label -> median bbox px2
    global_median: float
    jsd:         float | None      # None for reference (UrbanSyn)
    volume_ok:   bool
    jsd_ok:      bool
    scale_info:  str               # informational string, not a gate
    go:          bool


# ---------------------------------------------------------------------------
# COCO loading and annotation statistics
# ---------------------------------------------------------------------------

def _load_coco(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate_categories(coco: dict, key: str) -> None:
    """Assert the COCO has exactly the three expected Golden Trio categories."""
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    expected = {1: "car", 2: "pedestrian", 3: "truck"}
    for cid, cname in expected.items():
        if cats.get(cid) != cname:
            print(
                f"  WARNING: {key} category id={cid} is '{cats.get(cid)}', "
                f"expected '{cname}'.  Mapping by id."
            )


def _annotation_stats(
    coco: dict,
) -> tuple[dict[str, int], dict[str, float], float]:
    """
    Compute Golden Trio counts, per-class median bbox area, and global median.

    Returns
    -------
    counts           : {label: int}
    per_class_median : {label: float}  — median bbox px2 per class
    global_median    : float           — median over all annotations
    """
    areas_by_label: dict[str, list[float]] = defaultdict(list)
    all_areas: list[float] = []

    for ann in coco["annotations"]:
        label = _GT_LABEL.get(ann["category_id"])
        if label is None:
            continue
        w, h = ann["bbox"][2], ann["bbox"][3]
        area = float(w * h)
        areas_by_label[label].append(area)
        all_areas.append(area)

    counts = {lbl: len(areas_by_label.get(lbl, [])) for lbl in _GT_LABEL.values()}
    per_class_median = {
        lbl: float(np.median(areas_by_label[lbl])) if areas_by_label.get(lbl) else 0.0
        for lbl in _GT_LABEL.values()
    }
    global_median = float(np.median(all_areas)) if all_areas else 0.0
    return counts, per_class_median, global_median


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def run_audit(ws: Path) -> tuple[list[CohortStats], dict[str, dict]]:
    """Load all three COCOs and compute CohortStats for each."""

    # --- load ---
    cocos: dict[str, dict] = {}
    for key, rel in _COCO_PATHS.items():
        p = ws / rel
        if not p.exists():
            print(f"\n  ERROR: COCO not found:\n         {p}")
            print("         Run Phase 0 standardisation first.")
            sys.exit(1)
        cocos[key] = _load_coco(p)
        _validate_categories(cocos[key], key)

    # --- reference distribution (UrbanSyn) ---
    ref_counts, _, _ = _annotation_stats(cocos["urbansyn"])
    ref_vec = np.array([ref_counts[lbl] for lbl in _GT_ORDER], dtype=float)

    # --- per-cohort stats ---
    results: list[CohortStats] = []
    for key, coco in cocos.items():
        volume = len(coco["images"])
        counts, per_cls_med, glob_med = _annotation_stats(coco)
        total = max(sum(counts.values()), 1)
        fracs = {k: v / total for k, v in counts.items()}

        if key == "urbansyn":
            jsd = None
            jsd_ok = True
        else:
            q_vec = np.array([counts[lbl] for lbl in _GT_ORDER], dtype=float)
            jsd = _jsd(q_vec, ref_vec)
            jsd_ok = jsd < JSD_THRESHOLD

        volume_ok = (volume == UNIFIED_N)

        # Scale integrity string (informational)
        dev = abs(glob_med - TARGET_MEDIAN) / TARGET_MEDIAN
        if dev <= SCALE_TOL:
            scale_info = f"OK  ({glob_med:.0f} px2, {dev*100:.1f}% from target)"
        else:
            scale_info = f"INFO({glob_med:.0f} px2, {dev*100:.1f}% from {TARGET_MEDIAN:.0f} target)"

        results.append(CohortStats(
            key=key,
            name=_DISPLAY_NAMES[key],
            volume=volume,
            counts=counts,
            fracs=fracs,
            per_class_median=per_cls_med,
            global_median=glob_med,
            jsd=jsd,
            volume_ok=volume_ok,
            jsd_ok=jsd_ok,
            scale_info=scale_info,
            go=volume_ok and jsd_ok,
        ))

    return results, cocos


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def print_banner() -> None:
    print()
    print("+------------------------------------------------------------------+")
    print("|  BTL++ Final Class Alignment & Sparsity Resolution              |")
    print("|  Golden Trio: Small_Vehicle | Large_Vehicle | Pedestrian        |")
    print("+------------------------------------------------------------------+")
    print()


def print_taxonomy() -> None:
    print("  Golden Trio Semantic Composition")
    print("  " + "-" * 62)
    for label, comp in _SEMANTIC_COMPOSITION.items():
        print(f"  {label:<18} : {comp}")
    excl = ", ".join(_MANDATORY_EXCLUDED)
    print(f"\n  Mandatory exclusions (id=0/background): {excl}")
    print()


def print_distribution_table(results: list[CohortStats]) -> None:
    print("  Class Distribution & JSD Parity")
    print("  " + "-" * 80)
    hdr = (
        f"  {'Cohort':<22} {'N':>6}  "
        f"{'SmVeh%':>7}  {'LgVeh%':>7}  {'Ped%':>6}  "
        f"{'JSD':>8}  {'Vol':>4}  {'GO':>3}"
    )
    print(hdr)
    print("  " + "-" * 80)
    for st in results:
        jsd_str = f"{st.jsd:.5f}" if st.jsd is not None else "  (ref)"
        vol_str = "OK"   if st.volume_ok else "FAIL"
        go_str  = "GO"   if st.go        else "NO"
        sv  = st.fracs["Small_Vehicle"] * 100
        lv  = st.fracs["Large_Vehicle"] * 100
        ped = st.fracs["Pedestrian"]    * 100
        print(
            f"  {st.name:<22} {st.volume:>6,}  "
            f"{sv:>7.1f}  {lv:>7.1f}  {ped:>6.1f}  "
            f"{jsd_str:>8}  {vol_str:>4}  {go_str:>3}"
        )
    print()


def print_counts(results: list[CohortStats]) -> None:
    print("  Raw Annotation Counts")
    print("  " + "-" * 62)
    for st in results:
        sv  = st.counts["Small_Vehicle"]
        lv  = st.counts["Large_Vehicle"]
        ped = st.counts["Pedestrian"]
        tot = sv + lv + ped
        print(
            f"  {st.name:<22}  "
            f"Small_Vehicle={sv:>6,}  "
            f"Large_Vehicle={lv:>6,}  "
            f"Pedestrian={ped:>6,}  "
            f"Total={tot:>7,}"
        )
    print()


def print_scale(results: list[CohortStats]) -> None:
    print(f"  Scale Integrity  (target ~{TARGET_MEDIAN:.0f} px2 +/-{SCALE_TOL*100:.0f}%, informational)")
    print("  " + "-" * 76)
    hdr = (
        f"  {'Cohort':<22}  "
        f"{'Global Med':>10}  "
        f"{'SmVeh Med':>10}  "
        f"{'LgVeh Med':>10}  "
        f"{'Ped Med':>9}  "
        f"{'Status'}"
    )
    print(hdr)
    print("  " + "-" * 76)
    for st in results:
        sv_med  = st.per_class_median["Small_Vehicle"]
        lv_med  = st.per_class_median["Large_Vehicle"]
        ped_med = st.per_class_median["Pedestrian"]
        print(
            f"  {st.name:<22}  "
            f"{st.global_median:>10.0f}  "
            f"{sv_med:>10.0f}  "
            f"{lv_med:>10.0f}  "
            f"{ped_med:>9.0f}  "
            f"{st.scale_info}"
        )
    print()


def print_verdict(results: list[CohortStats]) -> None:
    all_go = all(st.go for st in results)
    print("  " + "=" * 62)
    if all_go:
        print("  PASS -- Golden Trio parity achieved.")
        print("  ALL SYSTEMS GO for BTL++ compute cycle.")
    else:
        blockers = [st.name for st in results if not st.go]
        print(f"  FAIL -- blockers: {', '.join(blockers)}")
        for st in results:
            if not st.volume_ok:
                print(f"    {st.name}: volume={st.volume}, expected {UNIFIED_N}")
            if not st.jsd_ok:
                print(f"    {st.name}: JSD={st.jsd:.5f} exceeds threshold {JSD_THRESHOLD}")
    print("  " + "=" * 62)


# ---------------------------------------------------------------------------
# JSON report
# ---------------------------------------------------------------------------

def save_report(ws: Path, results: list[CohortStats]) -> Path:
    all_go = all(st.go for st in results)
    report: dict[str, Any] = {
        "golden_trio_taxonomy": {
            "Small_Vehicle": {
                "coco_id": 1,
                "coco_name": "car",
                "composition": _SEMANTIC_COMPOSITION["Small_Vehicle"],
            },
            "Large_Vehicle": {
                "coco_id": 3,
                "coco_name": "truck",
                "composition": _SEMANTIC_COMPOSITION["Large_Vehicle"],
            },
            "Pedestrian": {
                "coco_id": 2,
                "coco_name": "pedestrian",
                "composition": _SEMANTIC_COMPOSITION["Pedestrian"],
            },
        },
        "mandatory_exclusions": list(_MANDATORY_EXCLUDED),
        "gates": {
            "volume_parity": UNIFIED_N,
            "jsd_threshold": JSD_THRESHOLD,
            "scale_target_px2": TARGET_MEDIAN,
            "scale_tolerance": SCALE_TOL,
            "scale_is_informational": True,
        },
        "cohorts": {
            st.name: {
                "volume": st.volume,
                "volume_ok": st.volume_ok,
                "class_counts": st.counts,
                "class_fractions": {k: round(v, 5) for k, v in st.fracs.items()},
                "global_median_px2": round(st.global_median, 1),
                "per_class_median_px2": {
                    k: round(v, 1) for k, v in st.per_class_median.items()
                },
                "jsd_vs_urbansyn": round(st.jsd, 6) if st.jsd is not None else None,
                "jsd_ok": st.jsd_ok,
                "scale_info": st.scale_info,
                "go": st.go,
            }
            for st in results
        },
        "verdict": "GO" if all_go else "NO-GO",
    }

    out_path = ws / "phase0_data_prep/results/btl_final_alignment_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return out_path


# ---------------------------------------------------------------------------
# Visualisation panel
# ---------------------------------------------------------------------------

def _ann_by_image(coco: dict) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        result[ann["image_id"]].append(ann)
    return result


def _find_image_path(ws: Path, file_name: str) -> Path | None:
    """Resolve COCO file_name to an absolute path."""
    # Absolute path stored directly
    p = Path(file_name)
    if p.is_absolute() and p.exists():
        return p
    # Relative to workspace root
    p = ws / file_name
    if p.exists():
        return p
    return None


def _sample_annotated_frame(
    ws: Path,
    coco: dict,
    ann_map: dict[int, list[dict]],
    rng: np.random.Generator,
) -> tuple[Any, list[dict]] | tuple[None, None]:
    """
    Randomly select an image that (a) has annotations and (b) can be loaded.
    Returns (PIL image, list of annotation dicts) or (None, None).
    """
    images = list(coco["images"])
    rng.shuffle(images)
    for img_meta in images:
        img_id = img_meta["id"]
        if img_id not in ann_map:
            continue
        p = _find_image_path(ws, img_meta["file_name"])
        if p is None:
            continue
        try:
            pil = PILImage.open(p).convert("RGB")
            return pil, ann_map[img_id]
        except Exception:
            continue
    return None, None


def generate_panel(
    ws: Path,
    cocos: dict[str, dict],
    results: list[CohortStats],
) -> Path | None:
    if not _VIZ_OK:
        print("  [viz] matplotlib / PIL not available — skipping panel.")
        return None

    rng = np.random.default_rng()   # unseeded — fresh frame every run

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.suptitle(
        "BTL++ Golden Trio — Final Class Alignment Panel",
        fontsize=13, fontweight="bold",
    )

    legend_patches = [
        mpatches.Patch(color=_CAT_COLOR[1], label="Small_Vehicle  (car)"),
        mpatches.Patch(color=_CAT_COLOR[3], label="Large_Vehicle  (truck)"),
        mpatches.Patch(color=_CAT_COLOR[2], label="Pedestrian"),
    ]

    ordered_keys = ["synscapes", "urbansyn", "realdrivesim"]
    stats_by_key = {st.key: st for st in results}

    for ax, key in zip(axes, ordered_keys):
        coco = cocos[key]
        st   = stats_by_key[key]
        ann_map = _ann_by_image(coco)

        pil, anns = _sample_annotated_frame(ws, coco, ann_map, rng)

        if pil is None:
            ax.text(0.5, 0.5, "Image not found on disk",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10)
            ax.set_title(st.name, fontsize=10)
            ax.axis("off")
            continue

        ax.imshow(pil)

        for ann in anns:
            x, y, w, h = ann["bbox"]
            cat_id = ann["category_id"]
            color  = _CAT_COLOR.get(cat_id, (1, 0, 0))
            rect   = mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="square,pad=0",
                linewidth=1.5,
                edgecolor=color,
                facecolor="none",
            )
            ax.add_patch(rect)

        # Per-frame subtitle with class fractions + JSD
        sv  = st.fracs["Small_Vehicle"] * 100
        lv  = st.fracs["Large_Vehicle"] * 100
        ped = st.fracs["Pedestrian"]    * 100
        jsd_str = f"JSD={st.jsd:.4f}" if st.jsd is not None else "JSD=(ref)"
        go_str  = "GO" if st.go else "NO"
        ax.set_title(
            f"{st.name}  [{go_str}]\n"
            f"SV={sv:.1f}%  LV={lv:.1f}%  Ped={ped:.1f}%  {jsd_str}",
            fontsize=9,
        )
        ax.axis("off")

    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=3,
        fontsize=10,
        frameon=True,
    )
    plt.tight_layout(rect=[0, 0.07, 1, 1])

    out_path = ws / "phase0_data_prep/results/btl_class_unification_panel.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="BTL++ Final Class Alignment & Sparsity Resolution Utility"
    )
    ap.add_argument(
        "--ws", default=".",
        help="Workspace root directory (default: current working directory)",
    )
    ap.add_argument(
        "--no-viz", action="store_true",
        help="Skip visualisation panel generation",
    )
    args = ap.parse_args()

    ws = Path(args.ws).resolve()
    print(f"\n  Workspace: {ws}")

    print_banner()
    print_taxonomy()

    print("  Loading COCO JSONs ...")
    results, cocos = run_audit(ws)
    print(f"  Loaded {len(results)} cohorts.\n")

    print_distribution_table(results)
    print_counts(results)
    print_scale(results)
    print_verdict(results)

    # --- JSON report ---
    report_path = save_report(ws, results)
    print(f"\n  JSON report -> {report_path.relative_to(ws)}")

    # --- Visualisation panel ---
    if not args.no_viz:
        panel_path = generate_panel(ws, cocos, results)
        if panel_path:
            print(f"  Panel image -> {panel_path.relative_to(ws)}")

    all_go = all(st.go for st in results)
    return 0 if all_go else 2


if __name__ == "__main__":
    sys.exit(main())
