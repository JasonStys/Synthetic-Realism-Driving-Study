#!/usr/bin/env python3
"""
Export two raw L3 RealDriveSim RGB frames for a silent-bus figure:

1) l3_silent_bus_exemplar_affected_RAW.png — largest bus area among
   **adverse-weather** ``instances`` that are in COCO (strong visual exemplar).
2) l3_silent_bus_exemplar_clean_RAW.png — a COCO frame *not* among the 454 paths,
   preferring **adverse** weather for fair A/B (same family as affected).

Data:
  - COCO: ``Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json``
  - Anomaly: ``phase0_data_prep/results/silent_bus_anomaly.json`` (unique paths: 454)

"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _affected_paths(silent: dict) -> set[str]:
    s: set[str] = set()
    for inst in silent["instances"]:
        p = (
            f"Datasets/synthetic/RealDriveSim/images__{inst['split']}/"
            f"rgb/{inst['scene']}/CS_FRONT/{inst['frame_ts']}.png"
        )
        s.add(p)
    return s


def _affected_exemplar_path(silent: dict, coco: dict, repo: Path) -> str:
    """
    Prefer a **largest-area** bus among **adverse-weather** instances that exist
    in COCO (visually strong exemplar for the paper). Fallback: first
    ``first_adverse_silent_instance``-style match.
    """
    fns = {im["file_name"] for im in coco["images"]}
    best_p = None
    best_a = -1
    for inst in silent["instances"]:
        if not str(inst.get("split", "")).startswith("adverse_weather"):
            continue
        p = (
            f"Datasets/synthetic/RealDriveSim/images__{inst['split']}/"
            f"rgb/{inst['scene']}/CS_FRONT/{inst['frame_ts']}.png"
        )
        if p not in fns or not (repo / p).is_file():
            continue
        a = int(inst.get("area_px2", 0))
        if a > best_a:
            best_a, best_p = a, p
    if best_p is not None:
        return best_p
    for inst in silent["instances"]:
        p = (
            f"Datasets/synthetic/RealDriveSim/images__{inst['split']}/"
            f"rgb/{inst['scene']}/CS_FRONT/{inst['frame_ts']}.png"
        )
        if p in fns and (repo / p).is_file():
            return p
    raise RuntimeError("No silent-bus path found that exists in COCO + on disk")


def _clean_exemplar_path(
    affected_paths: set[str], coco: dict, repo: Path
) -> str:
    """Not in 454; prefer **adverse** split first so the pair is visually comparable."""
    for im in sorted(coco["images"], key=lambda x: x["file_name"]):
        fn = im["file_name"]
        if fn in affected_paths or not (repo / fn).is_file():
            continue
        if "adverse_weather" in fn:
            return fn
    for im in coco["images"]:
        fn = im["file_name"]
        if fn not in affected_paths and (repo / fn).is_file():
            return fn
    raise RuntimeError("No COCO image outside the 454 affected paths")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root (default: two levels above this script).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: phase1_model_training/results/plots/stage1_training).",
    )
    args = ap.parse_args()
    repo = args.repo_root
    out = args.out_dir or (repo / "phase1_model_training/results/plots/stage1_training")
    out.mkdir(parents=True, exist_ok=True)

    silent_p = repo / "phase0_data_prep/results/silent_bus_anomaly.json"
    coco_p = repo / "Datasets/cache/btl/phase0_final/realdrivesim/train_coco.json"
    if not silent_p.is_file():
        raise SystemExit(f"Missing {silent_p}")
    if not coco_p.is_file():
        raise SystemExit(f"Missing {coco_p}")

    silent = json.loads(silent_p.read_text())
    coco = json.loads(coco_p.read_text())
    affected = _affected_paths(silent)

    with_p = _affected_exemplar_path(silent, coco, repo)
    clean = _clean_exemplar_path(affected, coco, repo)

    p_out = out / "l3_silent_bus_exemplar_affected_RAW.png"
    c_out = out / "l3_silent_bus_exemplar_clean_RAW.png"
    shutil.copy2(repo / with_p, p_out)
    shutil.copy2(repo / clean, c_out)
    print("AFFECTED (source):", with_p, "->", p_out.name)
    print("CLEAN   (source):", clean, "->", c_out.name)


if __name__ == "__main__":
    main()
