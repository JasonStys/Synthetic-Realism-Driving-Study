#!/usr/bin/env python3
"""Run UrbanSyn diagnostics (same logic as urbansyn_analysis.ipynb)."""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
URBAN_ROOT = PROJECT_ROOT / "Datasets" / "synthetic" / "UrbanSyn"
BBOX_DIR = URBAN_ROOT / "bbox2d"
RGB_DIR = URBAN_ROOT / "rgb"
FIGURES_DIR = PROJECT_ROOT / "phase0_data_prep" / "figures"
RESULTS_DIR = PROJECT_ROOT / "phase0_data_prep" / "results"

SMALL_THRESH = 32 * 32
MEDIUM_THRESH = 96 * 96
N_LIGHT = 200


def load_bbox_json(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("instances", data.get("annotations", []))


def class_entropy(counts: dict) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            h -= p * np.log(p)
    return float(h)


def main() -> int:
    if not BBOX_DIR.exists():
        print(f"ERROR: Missing {BBOX_DIR}. Run download_urbansyn.py first.", file=sys.stderr)
        return 1

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_labels = []
    areas = []
    aspect_ratios = []
    occlusions = []
    per_image_counts = []
    size_tiers = []

    json_files = sorted(BBOX_DIR.glob("bbox2d_*.json"))
    for jf in json_files:
        objs = load_bbox_json(jf)
        per_image_counts.append(len(objs))
        for o in objs:
            lab = str(o.get("label", "unknown")).lower()
            all_labels.append(lab)
            bb = o.get("bbox", {})
            w = float(bb.get("xMax", 0) - bb.get("xMin", 0))
            h = float(bb.get("yMax", 0) - bb.get("yMin", 0))
            if w > 0 and h > 0:
                area = w * h
                areas.append(area)
                aspect_ratios.append(w / h)
                if area < SMALL_THRESH:
                    size_tiers.append("Small")
                elif area < MEDIUM_THRESH:
                    size_tiers.append("Medium")
                else:
                    size_tiers.append("Large")
            occ = o.get("occlusion_percentage", 0)
            if occ is not None:
                occlusions.append(float(occ))

    label_counts = Counter(all_labels)
    n_classes = len(label_counts)
    H = class_entropy(dict(label_counts))
    H_max = np.log(n_classes) if n_classes > 1 else 1.0
    balance_score = H / H_max if H_max > 0 else 0
    maj = max(label_counts.values())
    minr = min(label_counts.values())
    imb_ratio = maj / minr if minr > 0 else 0

    print("UrbanSyn root:", URBAN_ROOT)
    print("BBox JSON files:", len(json_files))
    print("Total instances:", len(all_labels))
    print("Shannon H:", round(H, 4), "| balance (0-1):", round(balance_score, 4))
    print("maj/min ratio:", round(imb_ratio, 2))
    for k, v in label_counts.most_common():
        print(f"  {k:20s} {v:8d}  ({100*v/len(all_labels):.2f}%)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    labs, vals = zip(*label_counts.most_common())
    axes[0, 0].barh(labs[::-1], vals[::-1], color="steelblue")
    axes[0, 0].set_title("Instance count per class")

    st = Counter(size_tiers)
    for k in ("Small", "Medium", "Large"):
        st.setdefault(k, 0)
    axes[0, 1].bar(list(st.keys()), list(st.values()), color=["#55A868", "#E6A176", "#4C72B0"])
    axes[0, 1].set_title("BBox area tier (COCO thresholds)")

    axes[1, 0].hist(occlusions, bins=40, color="coral", edgecolor="white")
    axes[1, 0].set_title("Occlusion %")
    lim = min(5.0, float(np.percentile(aspect_ratios, 99.5))) if aspect_ratios else 5
    axes[1, 1].hist(aspect_ratios, bins=80, color="slategray", edgecolor="black", alpha=0.7)
    axes[1, 1].set_title("Aspect ratio (w/h)")
    axes[1, 1].set_xlim(0, lim)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "urbansyn_class_size_lighting.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", out_fig)

    v_vals = []
    if RGB_DIR.exists():
        pngs = list(RGB_DIR.glob("*.png"))
        if pngs:
            sample = random.sample(pngs, min(N_LIGHT, len(pngs)))
            for p in sample:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                v_vals.append(float(hsv[:, :, 2].mean()) / 255.0)
            print(f"Lighting: sampled {len(v_vals)} RGB images")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(v_vals, bins=40, color="gold", edgecolor="black")
            ax.set_title("UrbanSyn — mean V (HSV) per image")
            ax.set_xlabel("mean V (0–1)")
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "urbansyn_lighting_v.png", dpi=150, bbox_inches="tight")
            plt.close()
            print("Saved:", FIGURES_DIR / "urbansyn_lighting_v.png")
        else:
            print("RGB folder empty — download still in progress; re-run this script for lighting.")
    else:
        print("RGB folder missing — re-run after download completes for lighting.")

    summary = {
        "dataset": "UrbanSyn",
        "source": "https://huggingface.co/datasets/UrbanSyn/UrbanSyn",
        "n_bbox_files": len(json_files),
        "n_instances": len(all_labels),
        "class_counts": dict(label_counts),
        "class_entropy": float(H),
        "normalised_balance_entropy": float(balance_score),
        "majority_minority_ratio": float(imb_ratio),
        "size_tier_counts": dict(Counter(size_tiers)),
        "occlusion_mean": float(np.mean(occlusions)) if occlusions else None,
        "occlusion_std": float(np.std(occlusions)) if occlusions else None,
        "mean_v_brightness_sample": float(np.mean(v_vals)) if v_vals else None,
        "std_v_brightness_sample": float(np.std(v_vals)) if v_vals else None,
    }
    out_json = RESULTS_DIR / "urbansyn_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved:", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
