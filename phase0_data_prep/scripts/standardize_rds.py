#!/usr/bin/env python3
"""
standardize_rds.py — Temporal sync, reorganize, and validate RealDriveSim (L3 BTL).

Handles the mixed extracted/zip layout of the three weather splits and produces a
clean, research-grade directory with matched RGB + LiDAR + unified 2D labels per frame.

Output hierarchy
----------------
  <out>/<split>/<scene_id>/<timestamp>_rgb.png
  <out>/<split>/<scene_id>/<timestamp>_lidar.npz
  <out>/<split>/<scene_id>/<timestamp>_label.json   (unified 3-class annotations)
  <out>/<split>/<scene_id>/params.json               (per-scene intrinsic/extrinsic)
  <out>/integrity_report.csv                         (per-frame drop/keep status)
  <out>/manifest.json                                (COCO across all splits)

Usage (repo root)
-----------------
  # Dry-run — enumerate frames and report what would be written:
  python phase0_data_prep/scripts/standardize_rds.py --workspace . --dry-run

  # Full run:
  python phase0_data_prep/scripts/standardize_rds.py --workspace . \\
      --out Datasets/synthetic/RealDriveSim_standardized

  # Single split:
  python phase0_data_prep/scripts/standardize_rds.py --workspace . \\
      --split normal_weather_sampled --out Datasets/cache/rds_std_normal
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

from rds_label_to_unified import raw_annotation_to_unified  # noqa: E402
from realdrivesim_layout import RDS_SPLIT_SUFFIXES          # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CAMERA_SENSOR = "CS_FRONT"
LIDAR_SENSOR  = "HDL_32E"

# Per-split: where each modality lives on disk (or in a zip).
# Keys: split suffix → (images_rel, lidar_rel, labels_rel)
#   images_rel  : path inside images zip OR folder relative to rds_root
#   lidar_rel   : path inside lidar zip OR folder relative to rds_root
#   labels_rel  : path inside labels zip OR folder relative to rds_root
_SPLIT_LAYOUT: dict[str, dict[str, str]] = {
    "normal_weather_sampled": {
        "img_dir":   "images__normal_weather_sampled",
        "img_zip":   "images__normal_weather_sampled.zip",
        "lid_dir":   "lidar__normal_weather_sampled",
        "lid_zip":   "lidar__normal_weather_sampled.zip",
        "lbl_dir":   "labels_2d__normal_weather_sampled",
        "lbl_zip":   "labels_2d__normal_weather_sampled.zip",
        "cal_dir":   "calibration__normal_weather_sampled",
        # Batch 1 images ship as rgb/ at root (adverse batch 1 uses root rgb/ dir)
        "img_dir_alt": None,
    },
    "adverse_weather_batch_1": {
        "img_dir":   "rgb",                           # extracted at root
        "img_zip":   "images__adverse_weather_batch_1.zip",
        "lid_dir":   "lidar__adverse_weather_batch_1",
        "lid_zip":   "lidar__adverse_weather_batch_1.zip",
        "lbl_dir":   "labels_2d__adverse_weather_batch_1",
        "lbl_zip":   "labels_2d__adverse_weather_batch_1.zip",
        "cal_dir":   "calibration__adverse_weather_batch_1",
        "img_dir_alt": None,
    },
    "adverse_weather_batch_2": {
        "img_dir":   "images__adverse_weather_batch_2/rgb",   # extra rgb/ sub-folder
        "img_zip":   "images__adverse_weather_batch_2.zip",
        "lid_dir":   "lidar__adverse_weather_batch_2",
        "lid_zip":   "lidar__adverse_weather_batch_2.zip",
        "lbl_dir":   "labels_2d__adverse_weather_batch_2",
        "lbl_zip":   "labels_2d__adverse_weather_batch_2.zip",
        "cal_dir":   "calibration__adverse_weather_batch_2",
        "img_dir_alt": None,
    },
}

_TS_RE = re.compile(r"^(\d{18})")  # label stems: <18-digit-ts>_<hash>_<hash>


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

class FrameRef(NamedTuple):
    """Lightweight reference to a single modality file (disk or inside zip)."""
    split: str
    scene: str
    timestamp: str
    modality: str            # "rgb" | "lidar" | "label"
    disk_path: Path | None   # set when file is extracted on disk
    zip_path: Path | None    # set when file lives inside a zip
    zip_member: str | None   # member name within zip


def _open_zip_maybe(path: Path) -> zipfile.ZipFile | None:
    if path.is_file():
        try:
            return zipfile.ZipFile(path, "r")
        except zipfile.BadZipFile:
            return None
    return None


def _iter_zip_members(zf: zipfile.ZipFile) -> Iterator[str]:
    for name in zf.namelist():
        if not name.endswith("/") and "__MACOSX" not in name:
            yield name


def _scene_from_parts(parts: tuple[str, ...]) -> str | None:
    """Extract scene_NNNNNN from a path parts tuple."""
    for p in parts:
        if p.startswith("scene_"):
            return p
    return None


# ---------------------------------------------------------------------------
# Modality indexers
# ---------------------------------------------------------------------------

def index_rgb(rds_root: Path, split: str) -> dict[tuple[str, str], FrameRef]:
    """
    Return {(scene_id, timestamp): FrameRef} for all RGB images in this split.
    Checks extracted folder first; falls back to zip.
    """
    layout = _SPLIT_LAYOUT[split]
    index: dict[tuple[str, str], FrameRef] = {}

    # 1. Extracted folder
    img_dir = rds_root / layout["img_dir"]
    if img_dir.is_dir():
        for dp, _dirs, files in os.walk(img_dir):
            for fn in files:
                if not fn.lower().endswith(".png"):
                    continue
                full = Path(dp) / fn
                try:
                    rel_parts = full.relative_to(img_dir).parts
                except ValueError:
                    continue
                scene = _scene_from_parts(rel_parts)
                ts = Path(fn).stem
                if scene and ts.isdigit():
                    key = (scene, ts)
                    if key not in index:
                        index[key] = FrameRef(split, scene, ts, "rgb", full, None, None)

    # 2. Zip fallback for any missing
    zp = rds_root / layout["img_zip"]
    zf = _open_zip_maybe(zp)
    if zf is not None:
        try:
            for member in _iter_zip_members(zf):
                if not member.lower().endswith(".png"):
                    continue
                parts = tuple(Path(member.replace("\\", "/")).parts)
                scene = _scene_from_parts(parts)
                ts = Path(parts[-1]).stem if parts else ""
                if scene and ts.isdigit():
                    key = (scene, ts)
                    if key not in index:
                        index[key] = FrameRef(split, scene, ts, "rgb", None, zp, member)
        finally:
            zf.close()

    return index


def index_lidar(rds_root: Path, split: str) -> dict[tuple[str, str], FrameRef]:
    """Return {(scene_id, timestamp): FrameRef} for LiDAR .npz files."""
    layout = _SPLIT_LAYOUT[split]
    index: dict[tuple[str, str], FrameRef] = {}

    lid_dir = rds_root / layout["lid_dir"]
    if lid_dir.is_dir():
        for dp, _dirs, files in os.walk(lid_dir):
            for fn in files:
                if not fn.lower().endswith(".npz"):
                    continue
                full = Path(dp) / fn
                try:
                    rel_parts = full.relative_to(lid_dir).parts
                except ValueError:
                    continue
                scene = _scene_from_parts(rel_parts)
                ts = Path(fn).stem
                if scene and ts.isdigit():
                    key = (scene, ts)
                    if key not in index:
                        index[key] = FrameRef(split, scene, ts, "lidar", full, None, None)

    zp = rds_root / layout["lid_zip"]
    zf = _open_zip_maybe(zp)
    if zf is not None:
        try:
            for member in _iter_zip_members(zf):
                if not member.lower().endswith(".npz"):
                    continue
                parts = tuple(Path(member.replace("\\", "/")).parts)
                scene = _scene_from_parts(parts)
                ts = Path(parts[-1]).stem if parts else ""
                if scene and ts.isdigit():
                    key = (scene, ts)
                    if key not in index:
                        index[key] = FrameRef(split, scene, ts, "lidar", None, zp, member)
        finally:
            zf.close()

    return index


def index_labels(rds_root: Path, split: str) -> dict[tuple[str, str], FrameRef]:
    """
    Return {(scene_id, timestamp): FrameRef} for 2D label JSON files.
    Label stems are <18-digit-ts>_<hash1>_<hash2> — timestamp extracted by regex.
    """
    layout = _SPLIT_LAYOUT[split]
    index: dict[tuple[str, str], FrameRef] = {}

    lbl_dir = rds_root / layout["lbl_dir"]
    if lbl_dir.is_dir():
        for dp, _dirs, files in os.walk(lbl_dir):
            for fn in files:
                if not fn.lower().endswith(".json"):
                    continue
                m = _TS_RE.match(fn)
                if not m:
                    continue
                ts = m.group(1)
                full = Path(dp) / fn
                try:
                    rel_parts = full.relative_to(lbl_dir).parts
                except ValueError:
                    continue
                scene = _scene_from_parts(rel_parts)
                if scene:
                    key = (scene, ts)
                    if key not in index:
                        index[key] = FrameRef(split, scene, ts, "label", full, None, None)

    zp = rds_root / layout["lbl_zip"]
    zf = _open_zip_maybe(zp)
    if zf is not None:
        try:
            for member in _iter_zip_members(zf):
                if not member.lower().endswith(".json"):
                    continue
                parts = tuple(Path(member.replace("\\", "/")).parts)
                scene = _scene_from_parts(parts)
                fn = parts[-1] if parts else ""
                m = _TS_RE.match(fn)
                if not m or not scene:
                    continue
                ts = m.group(1)
                key = (scene, ts)
                if key not in index:
                    index[key] = FrameRef(split, scene, ts, "label", None, zp, member)
        finally:
            zf.close()

    return index


# ---------------------------------------------------------------------------
# Temporal sync
# ---------------------------------------------------------------------------

class SyncedFrame(NamedTuple):
    split: str
    scene: str
    timestamp: str
    rgb: FrameRef
    lidar: FrameRef
    label: FrameRef


def sync_split(rds_root: Path, split: str) -> tuple[list[SyncedFrame], list[dict]]:
    """
    Intersect RGB, LiDAR, and label indices on (scene, timestamp).
    Returns (synced_frames, dropped_rows) where dropped_rows are CSV-ready dicts.
    """
    rgb_idx   = index_rgb(rds_root, split)
    lid_idx   = index_lidar(rds_root, split)
    lbl_idx   = index_labels(rds_root, split)

    all_keys = set(rgb_idx) | set(lid_idx) | set(lbl_idx)
    synced: list[SyncedFrame] = []
    dropped: list[dict] = []

    for key in sorted(all_keys):
        scene, ts = key
        has_rgb = key in rgb_idx
        has_lid = key in lid_idx
        has_lbl = key in lbl_idx

        if has_rgb and has_lid and has_lbl:
            synced.append(SyncedFrame(
                split, scene, ts,
                rgb_idx[key], lid_idx[key], lbl_idx[key],
            ))
        else:
            dropped.append({
                "split":     split,
                "scene":     scene,
                "timestamp": ts,
                "reason":    " + ".join(
                    ([] if has_rgb else ["missing_rgb"])
                    + ([] if has_lid else ["missing_lidar"])
                    + ([] if has_lbl else ["missing_label"])
                ),
            })

    return synced, dropped


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

class ZipCache:
    """
    Keeps a small pool of open ZipFile handles keyed by path.
    Avoids the ~O(n²) overhead of re-opening a zip for every frame when all
    n frames for one modality live in the same archive.
    """
    def __init__(self) -> None:
        self._cache: dict[Path, zipfile.ZipFile] = {}

    def get(self, path: Path) -> zipfile.ZipFile | None:
        if path not in self._cache:
            zf = _open_zip_maybe(path)
            if zf is None:
                return None
            self._cache[path] = zf
        return self._cache[path]

    def close_all(self) -> None:
        for zf in self._cache.values():
            try:
                zf.close()
            except Exception:
                pass
        self._cache.clear()

    def __enter__(self) -> "ZipCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close_all()


def _read_bytes(ref: FrameRef, zc: ZipCache | None = None) -> bytes:
    """Read raw bytes from a FrameRef (disk or zip member)."""
    if ref.disk_path is not None:
        return ref.disk_path.read_bytes()
    assert ref.zip_path is not None and ref.zip_member is not None
    if zc is not None:
        zf = zc.get(ref.zip_path)
        if zf is not None:
            return zf.read(ref.zip_member)
    with zipfile.ZipFile(ref.zip_path, "r") as zf:
        return zf.read(ref.zip_member)


def _read_json(ref: FrameRef, zc: ZipCache | None = None) -> dict:
    raw = _read_bytes(ref, zc)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _write_file(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


# ---------------------------------------------------------------------------
# Label unification
# ---------------------------------------------------------------------------

def unify_label(raw: dict) -> dict:
    """
    Convert raw RDS annotation dict → unified 3-class label JSON.
    Skips static infrastructure; discards degenerate (<2px) boxes.
    """
    unified_anns: list[dict] = []
    for obj in raw.get("annotations", []):
        u = raw_annotation_to_unified(obj)
        if u is None:
            continue
        cat_id, cat_name = u
        box = obj.get("box") or {}
        x  = float(box.get("x", 0))
        y  = float(box.get("y", 0))
        bw = float(box.get("w", 0))
        bh = float(box.get("h", 0))
        if bw < 2 or bh < 2:
            continue
        area = float(obj.get("area", bw * bh))
        # Parse truncation / visibility from user_data if present
        extra: dict = {}
        ud_str = (obj.get("attributes") or {}).get("user_data", "")
        if isinstance(ud_str, str) and ud_str.strip():
            try:
                ud = json.loads(ud_str)
                if "truncation" in ud:
                    extra["truncation"] = float(ud["truncation"])
                if "visibility" in ud:
                    extra["visibility"] = float(ud["visibility"])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        unified_anns.append({
            "category_id":   int(cat_id) + 1,   # 1=car 2=ped 3=truck (COCO-style)
            "category_name": cat_name,
            "bbox":          [x, y, bw, bh],     # COCO [x, y, w, h]
            "area":          area,
            **extra,
        })
    return {"annotations": unified_anns}


# ---------------------------------------------------------------------------
# Calibration → params.json
# ---------------------------------------------------------------------------

def _quat_to_rotation_matrix(qw: float, qx: float, qy: float, qz: float) -> list[list[float]]:
    """Unit quaternion → 3×3 rotation matrix (row-major)."""
    n = math.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    if n < 1e-12:
        return [[1,0,0],[0,1,0],[0,0,1]]
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
    return [
        [1-2*(qy*qy+qz*qz),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [  2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz),   2*(qy*qz-qx*qw)],
        [  2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
    ]


def _make_T4x4(R: list[list[float]], t: dict) -> list[list[float]]:
    """Assemble 4×4 homogeneous transform from 3×3 R and translation dict."""
    tx, ty, tz = float(t["x"]), float(t["y"]), float(t["z"])
    return [
        [R[0][0], R[0][1], R[0][2], tx],
        [R[1][0], R[1][1], R[1][2], ty],
        [R[2][0], R[2][1], R[2][2], tz],
        [0.0,     0.0,     0.0,     1.0],
    ]


def parse_calibration(cal_json: dict, scene_id: str) -> dict:
    """
    Convert raw calibration JSON → clean params.json.

    Raw format: {"names": [...], "intrinsics": [...], "extrinsics": [...]}
    Output: {"scene_id": ..., "sensors": {name: {type, intrinsics?, extrinsics, T_4x4}}}
    """
    names      = cal_json.get("names", [])
    intrinsics = cal_json.get("intrinsics", [])
    extrinsics = cal_json.get("extrinsics", [])

    sensors: dict[str, dict] = {}
    for i, name in enumerate(names):
        entry: dict = {}

        # Sensor type heuristic
        if "FRONT" in name.upper() or "CAM" in name.upper() or name.startswith("CS"):
            entry["type"] = "camera"
        else:
            entry["type"] = "lidar"

        # Intrinsics (cameras only)
        if i < len(intrinsics) and entry["type"] == "camera":
            raw_k = intrinsics[i]
            entry["intrinsics"] = {
                "fx":   float(raw_k.get("fx", 0)),
                "fy":   float(raw_k.get("fy", 0)),
                "cx":   float(raw_k.get("cx", 0)),
                "cy":   float(raw_k.get("cy", 0)),
                "skew": float(raw_k.get("skew", 0)),
                "k1":   float(raw_k.get("k1", 0)),
                "k2":   float(raw_k.get("k2", 0)),
                "k3":   float(raw_k.get("k3", 0)),
                "k4":   float(raw_k.get("k4", 0)),
                "p1":   float(raw_k.get("p1", 0)),
                "p2":   float(raw_k.get("p2", 0)),
            }
            # Projection matrix K (3×3)
            fx, fy = entry["intrinsics"]["fx"], entry["intrinsics"]["fy"]
            cx, cy = entry["intrinsics"]["cx"], entry["intrinsics"]["cy"]
            sk     = entry["intrinsics"]["skew"]
            entry["K"] = [[fx, sk, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

        # Extrinsics
        if i < len(extrinsics):
            raw_e = extrinsics[i]
            t = raw_e.get("translation", {})
            r = raw_e.get("rotation", {})
            qw = float(r.get("qw", 1))
            qx = float(r.get("qx", 0))
            qy = float(r.get("qy", 0))
            qz = float(r.get("qz", 0))
            R = _quat_to_rotation_matrix(qw, qx, qy, qz)
            T = _make_T4x4(R, t if t else {"x": 0, "y": 0, "z": 0})
            entry["extrinsics"] = {
                "translation": [float(t.get("x",0)), float(t.get("y",0)), float(t.get("z",0))],
                "rotation_quat_wxyz": [qw, qx, qy, qz],
                "R_3x3": R,
                "T_4x4": T,
            }

        sensors[name] = entry

    return {"scene_id": scene_id, "sensors": sensors}


def load_calibration(rds_root: Path, split: str, scene: str) -> dict | None:
    """Load first calibration JSON for (split, scene). Returns parsed dict or None."""
    cal_dir = rds_root / _SPLIT_LAYOUT[split]["cal_dir"] / scene
    if cal_dir.is_dir():
        for cal_file in sorted(cal_dir.glob("*.json")):
            try:
                raw = json.loads(cal_file.read_text(encoding="utf-8"))
                return parse_calibration(raw, scene)
            except (json.JSONDecodeError, OSError):
                continue
    # Zip fallback
    zp = rds_root / f"{_SPLIT_LAYOUT[split]['cal_dir']}.zip"
    zf = _open_zip_maybe(zp)
    if zf is not None:
        try:
            prefix = f"{_SPLIT_LAYOUT[split]['cal_dir']}/{scene}/".replace("\\", "/")
            for member in _iter_zip_members(zf):
                if member.startswith(prefix) and member.endswith(".json"):
                    raw = json.loads(zf.read(member).decode("utf-8"))
                    return parse_calibration(raw, scene)
        except Exception:
            pass
        finally:
            zf.close()
    return None


# ---------------------------------------------------------------------------
# Core: process a single split
# ---------------------------------------------------------------------------

def process_split(
    rds_root: Path,
    split: str,
    out_root: Path,
    dry_run: bool,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Sync + write one split.
    Returns (keep_rows, drop_rows, coco_images) for the integrity report + manifest.
    """
    print(f"\n[{split}] Indexing modalities...", flush=True)
    synced, dropped = sync_split(rds_root, split)
    print(f"  Synced: {len(synced):,}  Dropped: {len(dropped):,}", flush=True)

    keep_rows: list[dict] = []
    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    ann_id = 1
    img_id = 1

    # Cache per-scene calibration to avoid re-reading each frame
    cal_cache: dict[str, dict | None] = {}
    params_written: set[str] = set()
    zc = ZipCache()  # reuse open zip handles across all frames in this split

    # Group frames by scene for batch processing and progress display
    by_scene: dict[str, list[SyncedFrame]] = defaultdict(list)
    for sf in synced:
        by_scene[sf.scene].append(sf)

    for scene, frames in sorted(by_scene.items()):
        # Write params.json once per scene
        if scene not in cal_cache:
            cal_cache[scene] = load_calibration(rds_root, split, scene)

        if not dry_run and scene not in params_written:
            params = cal_cache[scene]
            if params is not None:
                dest = out_root / split / scene / "params.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(params, indent=2), encoding="utf-8")
            params_written.add(scene)

        for sf in sorted(frames, key=lambda f: f.timestamp):
            ts = sf.timestamp
            out_scene = out_root / split / scene

            rgb_dest   = out_scene / f"{ts}_rgb.png"
            lid_dest   = out_scene / f"{ts}_lidar.npz"
            lbl_dest   = out_scene / f"{ts}_label.json"

            n_anns = 0
            skip_reason = ""

            if not dry_run:
                # RGB
                try:
                    _write_file(rgb_dest, _read_bytes(sf.rgb, zc))
                except Exception as exc:
                    skip_reason = f"rgb_error:{exc}"

                # LiDAR
                if not skip_reason:
                    try:
                        _write_file(lid_dest, _read_bytes(sf.lidar, zc))
                    except Exception as exc:
                        skip_reason = f"lidar_error:{exc}"

                # Label — parse, unify, write
                if not skip_reason:
                    try:
                        raw_lbl = _read_json(sf.label, zc)
                        unified = unify_label(raw_lbl)
                        lbl_dest.parent.mkdir(parents=True, exist_ok=True)
                        lbl_dest.write_text(json.dumps(unified, indent=2), encoding="utf-8")
                        n_anns = len(unified["annotations"])
                    except Exception as exc:
                        skip_reason = f"label_error:{exc}"
            else:
                # Dry-run: just parse label to count 3-class annotations (uses zip cache)
                try:
                    raw_lbl = _read_json(sf.label, zc)
                    unified = unify_label(raw_lbl)
                    n_anns = len(unified["annotations"])
                except Exception as exc:
                    skip_reason = f"label_parse_error:{exc}"

            if skip_reason:
                dropped.append({
                    "split": split, "scene": scene,
                    "timestamp": ts, "reason": skip_reason,
                })
                continue

            # COCO manifest entry
            rel = f"{split}/{scene}/{ts}_rgb.png"
            coco_images.append({
                "id":        img_id,
                "file_name": rel,
                "width":     2048,   # RealDriveSim CS_FRONT native resolution
                "height":    1024,
                "split":     split,
                "scene":     scene,
                "timestamp": ts,
            })
            # Annotations are already per-frame in unified JSON; mirror into manifest
            if not dry_run and n_anns > 0:
                try:
                    saved = json.loads(lbl_dest.read_text(encoding="utf-8"))
                    for ann in saved["annotations"]:
                        coco_annotations.append({
                            "id":          ann_id,
                            "image_id":    img_id,
                            "category_id": ann["category_id"],
                            "bbox":        ann["bbox"],
                            "area":        ann["area"],
                            "iscrowd":     0,
                        })
                        ann_id += 1
                except Exception:
                    pass

            keep_rows.append({
                "split":      split,
                "scene":      scene,
                "timestamp":  ts,
                "n_anns":     n_anns,
                "rgb_src":    "disk" if sf.rgb.disk_path else "zip",
                "lidar_src":  "disk" if sf.lidar.disk_path else "zip",
                "label_src":  "disk" if sf.label.disk_path else "zip",
                "status":     "dry_run" if dry_run else "written",
            })
            img_id += 1

    zc.close_all()
    return keep_rows, dropped, coco_images, coco_annotations


# ---------------------------------------------------------------------------
# Integrity check
# ---------------------------------------------------------------------------

def verify_output(out_root: Path, keep_rows: list[dict]) -> list[dict]:
    """
    Re-scan output directory and cross-check counts against keep_rows.
    Returns list of issue dicts (empty = clean).
    """
    issues: list[dict] = []
    for row in keep_rows:
        if row["status"] == "dry_run":
            continue
        split, scene, ts = row["split"], row["scene"], row["timestamp"]
        base = out_root / split / scene
        for suffix, modality in [("_rgb.png", "rgb"), ("_lidar.npz", "lidar"), ("_label.json", "label")]:
            p = base / f"{ts}{suffix}"
            if not p.is_file():
                issues.append({"split": split, "scene": scene,
                                "timestamp": ts, "missing": modality})
            elif p.stat().st_size == 0:
                issues.append({"split": split, "scene": scene,
                                "timestamp": ts, "corrupt": f"{modality}_zero_bytes"})
    return issues


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standardize RealDriveSim: temporal sync + clean hierarchy + validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[1] if "Usage" in __doc__ else "",
    )
    ap.add_argument("--workspace", type=Path, default=Path("."),
                    help="Repo root (default: .)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output directory (default: <workspace>/Datasets/cache/rds_standardized)")
    ap.add_argument("--split", choices=list(RDS_SPLIT_SUFFIXES) + ["all"], default="all",
                    help="Which split(s) to process (default: all)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Index and validate only; write nothing")
    ap.add_argument("--no-manifest", action="store_true",
                    help="Skip writing manifest.json (faster if only validating)")
    args = ap.parse_args()

    ws      = args.workspace.resolve()
    rds     = ws / "Datasets" / "synthetic" / "RealDriveSim"
    out_dir = (args.out or ws / "Datasets" / "cache" / "rds_standardized").resolve()

    if not rds.is_dir():
        print(f"ERROR: RealDriveSim root not found: {rds}", file=sys.stderr)
        return 1

    splits = list(RDS_SPLIT_SUFFIXES) if args.split == "all" else [args.split]

    if args.dry_run:
        print("DRY-RUN mode — no files will be written.")
    else:
        print(f"Output root: {out_dir}")

    all_keep: list[dict] = []
    all_drop: list[dict] = []
    all_coco_images: list[dict] = []
    all_coco_anns: list[dict] = []

    for split in splits:
        keep, drop, cimgs, canns = process_split(rds, split, out_dir, args.dry_run)
        all_keep.extend(keep)
        all_drop.extend(drop)
        all_coco_images.extend(cimgs)
        all_coco_anns.extend(canns)

    # ------------------------------------------------------------------
    # Integrity check (post-write)
    # ------------------------------------------------------------------
    issues: list[dict] = []
    if not args.dry_run:
        print("\nRunning integrity check...", flush=True)
        issues = verify_output(out_dir, all_keep)
        if issues:
            print(f"  WARNING: {len(issues)} integrity issue(s) found!", file=sys.stderr)
            for iss in issues[:10]:
                print(f"    {iss}", file=sys.stderr)
        else:
            print("  All output files verified OK.")

    # ------------------------------------------------------------------
    # Integrity report CSV
    # ------------------------------------------------------------------
    if not args.dry_run:
        report_path = out_dir / "integrity_report.csv"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        all_rows = (
            [{**r, "type": "keep"} for r in all_keep]
            + [{**r, "type": "drop"} for r in all_drop]
            + [{**r, "type": "issue"} for r in issues]
        )
        if all_rows:
            fields = sorted({k for r in all_rows for k in r.keys()})
            with open(report_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(all_rows)
            print(f"\nIntegrity report: {report_path}")

    # ------------------------------------------------------------------
    # COCO manifest
    # ------------------------------------------------------------------
    if not args.dry_run and not args.no_manifest:
        # Re-number annotation IDs sequentially
        for i, ann in enumerate(all_coco_anns, start=1):
            ann["id"] = i

        manifest = {
            "info": {
                "description": "RealDriveSim standardized — BTL L3 (3-class, temporally synced)",
                "version": "2.0",
                "splits": splits,
            },
            "licenses": [],
            "categories": [
                {"id": 1, "name": "car",        "supercategory": "vehicle"},
                {"id": 2, "name": "pedestrian",  "supercategory": "person"},
                {"id": 3, "name": "truck",        "supercategory": "vehicle"},
            ],
            "images":      all_coco_images,
            "annotations": all_coco_anns,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        print(f"Manifest: {manifest_path}  ({len(all_coco_images):,} images, {len(all_coco_anns):,} annotations)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    by_split_keep: dict[str, int] = defaultdict(int)
    by_split_drop: dict[str, int] = defaultdict(int)
    for r in all_keep:
        by_split_keep[r["split"]] += 1
    for r in all_drop:
        by_split_drop[r["split"]] += 1

    total_keep = sum(by_split_keep.values())
    total_drop = sum(by_split_drop.values())

    print(f"{'Split':<35} {'Kept':>8} {'Dropped':>9}")
    print("-" * 55)
    for split in splits:
        print(f"  {split:<33} {by_split_keep[split]:>8,} {by_split_drop[split]:>9,}")
    print("-" * 55)
    print(f"  {'TOTAL':<33} {total_keep:>8,} {total_drop:>9,}")

    if issues:
        print(f"\n  Integrity issues after write: {len(issues)}")

    drop_reasons: dict[str, int] = defaultdict(int)
    for r in all_drop:
        drop_reasons[r.get("reason", "unknown")] += 1
    if drop_reasons:
        print("\nDrop reasons:")
        for reason, n in sorted(drop_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason:<40} {n:>6,}")

    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
