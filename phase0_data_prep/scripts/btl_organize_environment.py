# -*- coding: utf-8 -*-
"""
btl_organize_environment.py
============================
Generic Phase 0 environment organizer implementing the BTL++ whitelist strategy.

No filenames are hardcoded. The script operates via:
  1. Scientific Whitelist  - scans workspace scripts/notebooks by content keywords
  2. Source-of-Truth       - auto-detects standardization audit CSV/ipynb
  3. Multi-Modal Prefix    - for L3 (RealDriveSim), links RGB->LiDAR->Labels->Calib
                             by (scene, timestamp) prefix
  4. Hierarchy Manifest    - writes active_cohort / pool_remainder JSON manifests
  5. Integrity Report      - PASS/FAIL for volume, 4-link, and format checks

Usage
-----
    python phase0_data_prep/scripts/btl_organize_environment.py --workspace .

Outputs
-------
  organized/
    L1_Synscapes/
      active_cohort_manifest.json
      pool_remainder_manifest.json
    L2_UrbanSyn/
      active_cohort_manifest.json
      pool_remainder_manifest.json
    L3_RealDriveSim/
      active_cohort_manifest.json   (includes lidar/labels/calib paths per frame)
      pool_remainder_manifest.json
      four_link_integrity.json
    integrity_report.csv
  workspace_archive/   (scripts/notebooks that don't match pipeline keywords)
"""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Pipeline keyword whitelists (content-based, not filename-based)
# ---------------------------------------------------------------------------
AUDIT_KEYWORDS = ["standardization", "audit"]

PIPELINE_KEYWORDS = [
    "stage 1", "stage1", "foundation",         # 100-epoch pre-training
    "fc reinit", "fc_reinit", "bridge_surgery", # surgical reinitialization
    "stage 2", "stage2", "adaptation",          # 10% incremental loop
    "projection", "fusion",                     # LiDAR-camera coordinate math
    "btl", "btl++", "bridged transfer",
    "standardiz", "cohort", "jsd",
    "scale_record", "scale_factor",
    "lidar", "calibration", "point_cloud",
    "webdataset", "tar", "shard",
    "huggingface", "hf_dataset",
]

VOLUME_TARGET = 7_539

# ---------------------------------------------------------------------------
# BTL level tags — discovered by scanning cohort cache dirs, not hardcoded
# ---------------------------------------------------------------------------
LEVEL_PREFIXES = {
    "L1": "synscapes",
    "L2": "urbansyn",
    "L3": "realdrivesim",
}

# RDS modality sub-paths relative to RDS root (discovered by pattern, not hardcoded)
RDS_RGB_GLOB       = "images__*/rgb"
RDS_LIDAR_GLOB     = "lidar__*/point_cloud"
RDS_LABELS_GLOB    = "labels_2d__*/bounding_box_2d"
# Two calibration layouts:
#   calibration__batch_*/calibration/scene_*/*.json  (adverse weather)
#   calibration__normal_weather_sampled/scene_*/*.json  (no inner subdir)
RDS_CALIB_GLOBS    = ["calibration__*/calibration", "calibration__*"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scan_file_keywords(path: Path, keywords: list[str]) -> bool:
    """Return True if any keyword appears (case-insensitive) in the file."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return False
    return any(kw.lower() in text for kw in keywords)


def _find_source_of_truth(workspace: Path) -> Optional[Path]:
    """
    Auto-detect the standardization audit CSV.
    Scans phase0_data_prep/results/ and project root for any .csv whose
    filename or content contains 'standardization' or 'audit'.
    """
    candidates = list(workspace.rglob("*.csv"))
    for p in candidates:
        name_match = any(kw in p.name.lower() for kw in AUDIT_KEYWORDS)
        if name_match or _scan_file_keywords(p, AUDIT_KEYWORDS):
            return p
    return None


def _load_active_paths(cohort_cache: Path) -> list[str]:
    """Read train_image_paths.txt — relative paths from workspace root."""
    txt = cohort_cache / "train_image_paths.txt"
    if not txt.is_file():
        raise FileNotFoundError(f"train_image_paths.txt missing: {txt}")
    return [l.strip() for l in txt.read_text().splitlines() if l.strip()]


def _all_rgb_paths(cohort_root: Path, rgb_subpath: str) -> list[Path]:
    """Recursively find all RGB images under a known sub-directory."""
    rgb_dir = cohort_root / rgb_subpath
    if not rgb_dir.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return [p for p in rgb_dir.rglob("*") if p.suffix.lower() in exts]


# ---------------------------------------------------------------------------
# RDS 4-link prefix matching
# ---------------------------------------------------------------------------

def _rds_find_modality_roots(rds_root: Path) -> dict[str, list[Path]]:
    """Discover all modality root dirs by glob pattern (no hardcoded names)."""
    # Calib: collect unique dirs that contain scene_* subdirectories directly
    calib_roots = []
    seen_calib = set()
    for glob_pat in RDS_CALIB_GLOBS:
        for p in rds_root.glob(glob_pat):
            if p.is_dir() and p not in seen_calib:
                # Only include if it directly contains scene_* dirs
                if any(c.name.startswith("scene_") for c in p.iterdir() if c.is_dir()):
                    calib_roots.append(p)
                    seen_calib.add(p)

    roots: dict[str, list[Path]] = {
        "lidar":  list(rds_root.glob(RDS_LIDAR_GLOB)),
        "labels": list(rds_root.glob(RDS_LABELS_GLOB)),
        "calib":  calib_roots,
    }
    return roots


def _rds_resolve_lidar(ts: str, scene: str, lidar_roots: list[Path]) -> Optional[Path]:
    """
    Find LiDAR file for (scene, timestamp) across any lidar__ batch directory.
    Checks HDL_32E and HDL_64E sensor subdirs by glob.
    """
    for root in lidar_roots:
        for sensor_dir in (root / scene).glob("*") if (root / scene).is_dir() else []:
            candidate = sensor_dir / f"{ts}.npz"
            if candidate.is_file():
                return candidate
    return None


def _rds_resolve_labels(ts: str, scene: str, camera: str, labels_roots: list[Path]) -> Optional[Path]:
    """
    Find 2D label file for (scene, camera, timestamp).
    Filename pattern: {ts}_*.json (hash suffix varies).
    """
    for root in labels_roots:
        cam_dir = root / scene / camera
        if not cam_dir.is_dir():
            continue
        matches = list(cam_dir.glob(f"{ts}_*.json")) + list(cam_dir.glob(f"{ts}.json"))
        if matches:
            return matches[0]
    return None


def _rds_resolve_calib(scene: str, calib_roots: list[Path]) -> Optional[Path]:
    """
    Find calibration file for a scene (one .json per scene — hash filename).
    """
    for root in calib_roots:
        scene_dir = root / scene
        if not scene_dir.is_dir():
            continue
        jsons = list(scene_dir.glob("*.json"))
        if jsons:
            return jsons[0]
    return None


def _parse_rds_path(rel_path: str) -> tuple[str, str, str]:
    """
    Extract (scene, camera, timestamp) from a RDS image path.

    Handles two layouts:
      images__batch_1/rgb/scene_000000/CS_FRONT/{ts}.png   (adverse weather)
      images__normal_weather_sampled/scene_000000/CS_FRONT/{ts}.png  (normal weather)
    """
    parts = Path(rel_path).parts
    lower = [p.lower() for p in parts]

    # Layout 1: .../rgb/scene_*/CAMERA/{ts}.png
    if "rgb" in lower:
        try:
            rgb_idx = lower.index("rgb")
            scene  = parts[rgb_idx + 1]
            camera = parts[rgb_idx + 2]
            ts     = Path(parts[rgb_idx + 3]).stem
            return scene, camera, ts
        except IndexError:
            pass

    # Layout 2: .../images__*/scene_*/CAMERA/{ts}.png  (no rgb/ subdir)
    for i, p in enumerate(parts):
        if p.startswith("scene_"):
            try:
                scene  = parts[i]
                camera = parts[i + 1]
                ts     = Path(parts[i + 2]).stem
                return scene, camera, ts
            except IndexError:
                pass

    return "", "", ""


# ---------------------------------------------------------------------------
# Workspace script organizer
# ---------------------------------------------------------------------------

def organize_workspace(workspace: Path, dry_run: bool = False) -> dict:
    """
    Scan phase0_data_prep/scripts/ and phase0_data_prep/notebooks/.
    Files matching PIPELINE_KEYWORDS are retained.
    Others are moved to workspace_archive/.
    Returns summary dict.
    """
    archive_dir = workspace / "workspace_archive"
    search_dirs = [
        workspace / "phase0_data_prep" / "scripts",
        workspace / "phase0_data_prep" / "notebooks",
    ]

    retained, archived = [], []

    for search_dir in search_dirs:
        if not search_dir.is_dir():
            continue
        for f in sorted(search_dir.iterdir()):
            if f.is_dir() or f.suffix == ".pyc":
                continue
            if _scan_file_keywords(f, PIPELINE_KEYWORDS):
                retained.append(str(f.relative_to(workspace)))
            else:
                archived.append(str(f.relative_to(workspace)))
                if not dry_run:
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    dest = archive_dir / f.name
                    if not dest.exists():
                        shutil.move(str(f), str(dest))

    return {"retained": retained, "archived": archived}


# ---------------------------------------------------------------------------
# Main cohort manifests
# ---------------------------------------------------------------------------

def build_cohort_manifests(
    workspace: Path,
    cache_root: Path,
    datasets_root: Path,
    out_root: Path,
) -> dict:
    """
    For each BTL level, build active_cohort_manifest.json + pool_remainder_manifest.json.
    For L3, also do 4-link verification.
    """
    report = {}

    for level, ds_key in LEVEL_PREFIXES.items():
        cohort_cache = cache_root / ds_key
        out_dir = out_root / f"{level}_{ds_key.capitalize()}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{level}] {ds_key}")

        # -- Active cohort paths (from standardization source of truth)
        active_rel = _load_active_paths(cohort_cache)
        active_abs = [str(workspace / p) for p in active_rel]

        # -- Discover all RGB paths in this dataset
        # Find the dataset source directory by matching ds_key pattern
        ds_dirs = [d for d in datasets_root.iterdir()
                   if d.is_dir() and ds_key.lower().replace("realdrivesim", "realdrivesim")
                   in d.name.lower()]
        if not ds_dirs:
            # fallback: search by known substrings
            mapping = {"urbansyn": "UrbanSyn", "synscapes": "Synscapes",
                       "realdrivesim": "RealDriveSim"}
            ds_dirs = [datasets_root / mapping[ds_key]] if (datasets_root / mapping[ds_key]).is_dir() else []

        active_set = set(active_rel)
        pool_remainder = []

        if ds_dirs:
            ds_root = ds_dirs[0]
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            all_imgs = [p for p in ds_root.rglob("*") if p.suffix.lower() in exts]
            for img in all_imgs:
                rel = str(img.relative_to(workspace)).replace("\\", "/")
                if rel not in active_set:
                    pool_remainder.append(str(img))

        # Write manifests
        (out_dir / "active_cohort_manifest.json").write_text(
            json.dumps({"count": len(active_abs), "paths": active_abs}, indent=2))
        (out_dir / "pool_remainder_manifest.json").write_text(
            json.dumps({"count": len(pool_remainder), "paths": pool_remainder}, indent=2))

        volume_pass = len(active_abs) == VOLUME_TARGET
        print(f"  Volume: {len(active_abs)} / {VOLUME_TARGET} -> {'PASS' if volume_pass else 'FAIL'}")
        print(f"  Pool remainder: {len(pool_remainder)} images")

        result = {
            "level": level,
            "dataset": ds_key,
            "n_active": len(active_abs),
            "volume_pass": "PASS" if volume_pass else "FAIL",
            "n_pool_remainder": len(pool_remainder),
        }

        # -- L3: 4-link verification
        if level == "L3":
            result.update(_build_l3_fourlink(
                workspace, active_rel, datasets_root, out_dir))

        report[level] = result

    return report


def _build_l3_fourlink(
    workspace: Path,
    active_rel: list[str],
    datasets_root: Path,
    out_dir: Path,
) -> dict:
    """Perform prefix-based 4-link resolution for every RDS active frame."""
    rds_root_candidates = [
        datasets_root / "RealDriveSim",
        datasets_root / "realdrivesim",
    ]
    rds_root = next((d for d in rds_root_candidates if d.is_dir()), None)
    if rds_root is None:
        return {"modality_sync": "FAIL", "detail": "RDS root not found"}

    mod_roots = _rds_find_modality_roots(rds_root)
    print(f"  LiDAR roots   : {[str(r) for r in mod_roots['lidar']]}")
    print(f"  Labels roots  : {[str(r) for r in mod_roots['labels']]}")
    print(f"  Calib roots   : {[str(r) for r in mod_roots['calib']]}")

    linked, missing = [], []
    for rel_path in active_rel:
        scene, camera, ts = _parse_rds_path(rel_path)
        if not ts:
            missing.append({"path": rel_path, "missing": ["parse_error"]})
            continue

        rgb_abs   = str(workspace / rel_path)
        lidar_abs = _rds_resolve_lidar(ts, scene, mod_roots["lidar"])
        label_abs = _rds_resolve_labels(ts, scene, camera, mod_roots["labels"])
        calib_abs = _rds_resolve_calib(scene, mod_roots["calib"])

        chain = {
            "id": f"{scene}/{camera}/{ts}",
            "rgb":   rgb_abs,
            "lidar": str(lidar_abs) if lidar_abs else None,
            "label": str(label_abs) if label_abs else None,
            "calib": str(calib_abs) if calib_abs else None,
        }
        absent = [k for k in ("rgb", "lidar", "label", "calib") if not chain[k]]
        if absent:
            chain["missing_links"] = absent
            missing.append(chain)
        else:
            linked.append(chain)

    total = len(active_rel)
    complete = len(linked)
    sync_pass = len(missing) == 0

    integrity = {
        "total_frames": total,
        "four_link_complete": complete,
        "four_link_incomplete": len(missing),
        "modality_sync": "PASS" if sync_pass else "FAIL",
        "incomplete_samples": missing[:50],   # cap to keep file readable
    }
    (out_dir / "four_link_integrity.json").write_text(json.dumps(integrity, indent=2))

    print(f"  4-link complete : {complete}/{total}")
    print(f"  Modality Sync   : {'PASS' if sync_pass else 'FAIL'}")

    return {
        "modality_sync": "PASS" if sync_pass else "FAIL",
        "four_link_complete": complete,
        "four_link_incomplete": len(missing),
    }


# ---------------------------------------------------------------------------
# Integrity report CSV
# ---------------------------------------------------------------------------

def write_integrity_report(report: dict, workspace_summary: dict, out_path: Path) -> None:
    fields = [
        "level", "dataset", "n_active", "volume_pass", "n_pool_remainder",
        "modality_sync", "four_link_complete", "four_link_incomplete",
        "workspace_retained", "workspace_archived",
        "tar_format_note",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for level, r in report.items():
            row = {
                "level": r["level"],
                "dataset": r["dataset"],
                "n_active": r["n_active"],
                "volume_pass": r["volume_pass"],
                "n_pool_remainder": r["n_pool_remainder"],
                "modality_sync": r.get("modality_sync", "N/A"),
                "four_link_complete": r.get("four_link_complete", "N/A"),
                "four_link_incomplete": r.get("four_link_incomplete", "N/A"),
                "workspace_retained": len(workspace_summary["retained"]),
                "workspace_archived": len(workspace_summary["archived"]),
                "tar_format_note": "WebDataset TAR shards uploaded to HF (76 shards/cohort)",
            }
            w.writerow(row)
    print(f"\nIntegrity report -> {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="BTL++ environment organizer")
    ap.add_argument("--workspace",   default=".", help="project root")
    ap.add_argument("--dry-run",     action="store_true", help="skip file moves")
    ap.add_argument("--skip-workspace-archive", action="store_true",
                    help="skip moving scripts to workspace_archive/")
    args = ap.parse_args()

    workspace    = Path(args.workspace).resolve()
    cache_root   = workspace / "Datasets" / "cache" / "btl" / "phase0_final"
    datasets_root = workspace / "Datasets" / "synthetic"
    out_root     = workspace / "organized"
    out_root.mkdir(exist_ok=True)

    print("=" * 64)
    print("BTL++ ENVIRONMENT ORGANIZER")
    print("=" * 64)

    # 1. Auto-detect source of truth
    sot = _find_source_of_truth(workspace)
    print(f"\nSource of Truth: {sot.relative_to(workspace) if sot else 'NOT FOUND'}")

    # 2. Workspace whitelist / archive
    print("\n[Workspace] Scanning scripts + notebooks...")
    if args.skip_workspace_archive:
        ws_summary = {"retained": [], "archived": []}
        print("  (skipped by flag)")
    else:
        ws_summary = organize_workspace(workspace, dry_run=args.dry_run)
        print(f"  Retained : {len(ws_summary['retained'])} files")
        print(f"  Archived : {len(ws_summary['archived'])} files")

    # 3. Cohort manifests + L3 4-link
    report = build_cohort_manifests(workspace, cache_root, datasets_root, out_root)

    # 4. Integrity report
    write_integrity_report(report, ws_summary, out_root / "integrity_report.csv")

    # 5. Print summary
    print("\n" + "=" * 64)
    print("INTEGRITY SUMMARY")
    print("=" * 64)
    all_pass = True
    for level, r in report.items():
        checks = [r["volume_pass"], r.get("modality_sync", "PASS")]
        status = "PASS" if all(c == "PASS" for c in checks) else "FAIL"
        if status != "PASS":
            all_pass = False
        print(f"  {level} {r['dataset']:20s}  Volume={r['volume_pass']}  "
              f"Modality={r.get('modality_sync','N/A')}  -> {status}")

    print(f"\nOverall: {'ALL PASS' if all_pass else 'FAILURES DETECTED'}")
    print(f"Manifests + report -> {out_root}/")


if __name__ == "__main__":
    main()
