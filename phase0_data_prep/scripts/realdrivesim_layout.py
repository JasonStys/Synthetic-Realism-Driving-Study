"""RealDriveSim on-disk layout: modality__split folders (BTL / L3)."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any

import yaml

# Canonical weather splits (see Datasets/synthetic/RealDriveSim/README_FOLDER_NAMES.txt)
RDS_SPLIT_SUFFIXES = (
    "normal_weather_sampled",
    "adverse_weather_batch_1",
    "adverse_weather_batch_2",
)

IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
LIDAR_SUFFIXES = {".bin", ".pcd", ".npy", ".npz", ".ply"}
LABEL_SUFFIXES = {".json", ".txt"}
CALIB_SUFFIXES = {".txt", ".json", ".yaml", ".yml"}


def rds_training_rgb_dir(rds_root: Path) -> Path:
    """COCO / BTL training pool lives under normal sampled RGB."""
    d = rds_root / "images__normal_weather_sampled"
    if d.is_dir():
        return d
    cands = sorted(p for p in rds_root.glob("images__*") if p.is_dir())
    return cands[0] if cands else rds_root


def _count_files(root: Path, suffixes: set[str]) -> int:
    if not root.is_dir():
        return 0
    n = 0
    for _dir, _sub, files in os.walk(root):
        for fn in files:
            if Path(fn).suffix.lower() in suffixes:
                n += 1
    return n


def count_zip_members(zip_path: Path, suffixes: set[str]) -> int:
    """Count archive members with given suffixes (skips dirs and __MACOSX)."""
    if not zip_path.is_file():
        return 0
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            return sum(
                1
                for n in z.namelist()
                if not n.endswith("/")
                and "__MACOSX" not in n
                and Path(n).suffix.lower() in suffixes
            )
    except (zipfile.BadZipFile, OSError):
        return 0


def effective_rgb_count(rds_root: Path, split_suffix: str) -> int:
    """Folder RGB count if non-empty; else count inside ``images__<split>.zip``."""
    img = modality_dir(rds_root, "images", split_suffix)
    n_dir = _count_files(img, IMG_SUFFIXES)
    if n_dir > 0:
        return n_dir
    z = rds_root / f"images__{split_suffix}.zip"
    return count_zip_members(z, IMG_SUFFIXES)


def effective_label_count(rds_root: Path, split_suffix: str) -> int:
    """Folder label count if non-empty; else ``labels_2d__<split>.zip``."""
    lab = modality_dir(rds_root, "labels_2d", split_suffix)
    n_dir = _count_files(lab, LABEL_SUFFIXES)
    if n_dir > 0:
        return n_dir
    z = rds_root / f"labels_2d__{split_suffix}.zip"
    return count_zip_members(z, LABEL_SUFFIXES)


def modality_dir(rds_root: Path, modality: str, split_suffix: str) -> Path:
    return rds_root / f"{modality}__{split_suffix}"


def calibration_dirs_for_split(rds_root: Path, split_suffix: str) -> list[Path]:
    """Primary ``calibration__*`` plus optional ``calib__*`` / ``calib_rgb__*`` (normal split)."""
    names = (
        f"calibration__{split_suffix}",
        f"calib__{split_suffix}",
        f"calib_rgb__{split_suffix}",
    )
    return [rds_root / n for n in names if (rds_root / n).is_dir()]


def load_rds_weather_reference_mix(protocol_yaml: Path) -> dict[str, float] | None:
    """Research prior: majority clear / normal; adverse long-tail (not equal thirds)."""
    if not protocol_yaml.is_file():
        return None
    with open(protocol_yaml, encoding="utf-8") as f:
        d: dict[str, Any] = yaml.safe_load(f) or {}
    sec = (d.get("realdrivesim_l3") or {}).get("weather_reporting") or {}
    ref = sec.get("reference_mix_fractions")
    if not isinstance(ref, dict) or not ref:
        return None
    out: dict[str, float] = {}
    for k in RDS_SPLIT_SUFFIXES:
        v = ref.get(k)
        if v is None:
            return None
        out[k] = float(v)
    s = sum(out.values())
    if s <= 0:
        return None
    return {k: out[k] / s for k in RDS_SPLIT_SUFFIXES}


def rds_modality_inventory_rows(rds_root: Path) -> list[dict[str, str | int | bool]]:
    """Per weather split: folder + zip-aware counts for RGB and labels."""
    rows: list[dict[str, str | int | bool]] = []
    for suf in RDS_SPLIT_SUFFIXES:
        img = modality_dir(rds_root, "images", suf)
        lid = modality_dir(rds_root, "lidar", suf)
        lab = modality_dir(rds_root, "labels_2d", suf)
        cal_dirs = calibration_dirs_for_split(rds_root, suf)
        n_cal = sum(_count_files(p, CALIB_SUFFIXES) for p in cal_dirs)
        img_zip = rds_root / f"images__{suf}.zip"
        lab_zip = rds_root / f"labels_2d__{suf}.zip"
        n_rgb_eff = effective_rgb_count(rds_root, suf)
        n_lbl_eff = effective_label_count(rds_root, suf)
        rows.append(
            {
                "split": suf,
                "images_dir": img.is_dir(),
                "images_zip": img_zip.is_file(),
                "n_rgb_files_folder": _count_files(img, IMG_SUFFIXES),
                "n_rgb_files_effective": n_rgb_eff,
                "lidar_dir": lid.is_dir(),
                "n_lidar_files": _count_files(lid, LIDAR_SUFFIXES),
                "labels_2d_dir": lab.is_dir(),
                "labels_2d_zip": lab_zip.is_file(),
                "n_label_files_folder": _count_files(lab, LABEL_SUFFIXES),
                "n_label_files_effective": n_lbl_eff,
                "calibration_dirs": ",".join(p.name for p in cal_dirs) if cal_dirs else "",
                "n_calib_files": n_cal,
            }
        )
    return rows


def rds_weather_distribution_rows(
    rds_root: Path,
    protocol_yaml: Path | None = None,
) -> list[dict[str, str | float]]:
    """Empirical RGB-based weather fractions + optional YAML reference mix."""
    inv = rds_modality_inventory_rows(rds_root)
    total = float(sum(int(r["n_rgb_files_effective"]) for r in inv)) or 1.0
    ref = load_rds_weather_reference_mix(protocol_yaml) if protocol_yaml else None
    rows: list[dict[str, str | float]] = []
    for r in inv:
        suf = str(r["split"])
        n = int(r["n_rgb_files_effective"])
        emp = n / total
        row: dict[str, str | float] = {
            "split": suf,
            "n_rgb_effective": n,
            "empirical_fraction": round(emp, 4),
            "empirical_pct": round(100.0 * emp, 2),
            "note": "",
        }
        if ref and suf in ref:
            row["reference_fraction"] = round(ref[suf], 4)
            row["reference_pct"] = round(100.0 * ref[suf], 2)
        else:
            row["reference_fraction"] = ""
            row["reference_pct"] = ""
        rows.append(row)
    return rows


def list_zip_image_members(zip_path: Path) -> list[str]:
    if not zip_path.is_file():
        return []
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            return [
                n
                for n in z.namelist()
                if not n.endswith("/")
                and "__MACOSX" not in n
                and Path(n).suffix.lower() in IMG_SUFFIXES
            ]
    except (zipfile.BadZipFile, OSError):
        return []


def list_folder_image_paths(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if Path(fn).suffix.lower() in IMG_SUFFIXES:
                out.append(Path(dp) / fn)
    return out
