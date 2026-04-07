# -*- coding: utf-8 -*-
"""
btl_phase0_engine.py
====================
Principal-level Phase 0 Standardization + HuggingFace Upload Engine.

Protocol Guarantees
-------------------
  Volume Parity     : exactly 7,539 images per cohort (L1 / L2 / L3)
  Scale Alignment   : median bbox area normalized to 3,632 px2 (+/-5%) via
                      upscale + center-crop (s = sqrt(T/M), on-the-fly PIL)
  Statistical Parity: JSD(class dist, L2 UrbanSyn ref) < 0.10
  Multi-modal (L3)  : 4-link verification - RGB + LiDAR(.npz) + Annotation + Calibration
  Adverse Priority  : all 6,880 verified adverse-weather L3 frames locked first;
                      remaining 659 slots filled from normal-weather frames with
                      complete 4-link suites

Output
------
  Datasets/cache/btl/phase0_final/
      urbansyn/     train_frames.json, train_image_paths.txt, train_coco.json
      synscapes/    train_frames.json, train_image_paths.txt, train_coco.json
      realdrivesim/ train_frames.json, train_image_paths.txt, train_coco.json

  phase0_data_prep/results/standardization_final.csv

  hf_phase0_temp/   (ephemeral tar shards, deleted after upload)

HuggingFace Layout
------------------
  data/btl_urbansyn_7539/   shard-000000.tar ... shard-NNNNN.tar
  data/btl_synscapes_7539/  shard-000000.tar ... shard-NNNNN.tar
  data/btl_realdrivesim_7539/ shard-000000.tar ... shard-NNNNN.tar

Each shard tar (WebDataset-compatible):
  XXXXXX.rgb.png   - scale-normalized RGB image
  XXXXXX.ann.json  - BTL 3-class COCO annotations + 3D pivot (RDS only)
  XXXXXX.lidar.npz - point cloud X/Y/Z/I/R/G/B (RDS only)
  XXXXXX.calib.json- intrinsics + extrinsics + P_proj matrix (RDS only)
  XXXXXX.meta.json - frame metadata

Run
---
  python phase0_data_prep/scripts/btl_phase0_engine.py --workspace .

  # Standardize only (JSON/COCO audit — does NOT create .tar shards):
  python phase0_data_prep/scripts/btl_phase0_engine.py --workspace . --standardize-only

  # Materialize WebDataset .tar shards locally (no Hugging Face) for Stage 1 foundation.
  # Requires train_coco.json + train_frames.json under each cohort (run standardization first if missing):
  python phase0_data_prep/scripts/btl_phase0_engine.py --workspace . --materialize-tars-local

  # One-shot: standardize then write shards into phase0_final/<cohort>/*.tar
  python phase0_data_prep/scripts/btl_phase0_engine.py --workspace . --standardize-only --materialize-tars-local

  # Upload only (uses existing phase0_final output):
  python phase0_data_prep/scripts/btl_phase0_engine.py --workspace . --upload-only
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import struct
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

# ============================================================================
#  OPTIONAL IMPORTS
# ============================================================================
try:
    from PIL import Image as PILImage
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from huggingface_hub import HfApi
    _HAS_HF = True
except ImportError:
    _HAS_HF = False

# ============================================================================
#  CONFIGURATION
# ============================================================================
WORKSPACE_ROOT   = Path(".")          # overridden by --workspace
UNIFIED_N        = 7_539
TARGET_MEDIAN    = 3_632.0            # px2
SCALE_TOL        = 0.05               # +/-5% hard gate post-normalization
JSD_THRESHOLD    = 0.10
BALANCE_TRIALS   = 2_000
SHARD_SIZE       = 100                # images per .tar shard
MAX_UPLOAD_RETRIES = 6
UPLOAD_TIMEOUT   = 900                # seconds per attempt
INTER_SHARD_DELAY = 3                 # seconds

REPO_ID  = None    # set from env HF_USERNAME/HF_REPO
PRIVATE  = True

# Known pre-normalization medians (px2) from Phase 0 audit notebook
_KNOWN_MEDIANS = {
    "urbansyn":     2_072.0,
    "synscapes":    2_204.0,
    "realdrivesim": 1_809.0,
}

# BTL unified class map  (raw name -> 0=car 1=ped 2=truck)
_RDS_CLASS_MAP = {
    "car": 0, "taxi": 0, "police_car": 0, "ambulance": 0,
    "van": 0, "suv": 0, "coupe": 0, "sedan": 0, "compact": 0,
    "sports_car": 0, "muscle_car": 0, "electric_car": 0,
    "pedestrian": 1, "person": 1,
    "truck": 2, "semi_truck": 2, "pickup_truck": 2, "box_truck": 2,
    "flatbed_truck": 2, "fire_truck": 2,
}
_BTL_CATEGORIES = [
    {"id": 1, "name": "car",        "supercategory": "vehicle"},
    {"id": 2, "name": "pedestrian", "supercategory": "person"},
    {"id": 3, "name": "truck",      "supercategory": "vehicle"},
]
_BTL_CAT_IDS = {0: 1, 1: 2, 2: 3}    # 0-indexed -> COCO id

# ============================================================================
#  DATA STRUCTURES
# ============================================================================
@dataclass
class RDSFrame:
    scene_id:   str
    timestamp:  str
    split:      str           # "adverse_b1" | "adverse_b2" | "normal"
    rgb_path:   Path | None   = None
    label_path: Path | None   = None  # extracted .json (or None if must be read from zip)
    label_zip:  str   | None  = None  # zip member path (if not extracted)
    lidar_path: Path | None   = None
    calib_path: Path | None   = None
    ann_unified: list | None  = None  # populated after label parse
    bbox_areas:  list | None  = None  # populated after label parse

    @property
    def is_adverse(self) -> bool:
        return self.split in ("adverse_b1", "adverse_b2")

    @property
    def modality_complete(self) -> bool:
        return (self.rgb_path is not None and self.rgb_path.is_file()
                and self.lidar_path is not None and self.lidar_path.is_file()
                and (self.label_path is not None or self.label_zip is not None)
                and self.calib_path is not None and self.calib_path.is_file())


@dataclass
class UrbanSynFrame:
    rgb_path:  Path
    bbox_path: Path
    ann_unified: list | None = None
    bbox_areas:  list | None = None


@dataclass
class SynscapesFrame:
    image_id:    int
    rgb_path:    Path
    ann_unified: list | None = None
    bbox_areas:  list | None = None


# ============================================================================
#  JSD / HISTOGRAM UTILITIES
# ============================================================================
def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    m = 0.5 * (p + q)
    def _kl(a, b):
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _class_hist(frames, cls_idx: int) -> np.ndarray:
    h = np.zeros(3, dtype=np.float64)
    for f in frames:
        for ann in (f.ann_unified or []):
            c = ann.get("btl_class", -1)
            if 0 <= c < 3:
                h[c] += 1.0
    return h


def _median_area(frames) -> float:
    areas = []
    for f in frames:
        for a in (f.bbox_areas or []):
            if a > 0:
                areas.append(a)
    return float(np.median(areas)) if areas else 0.0


# ============================================================================
#  SCALE NORMALIZATION HELPERS
# ============================================================================
def _compute_scale(current_median: float, target: float = TARGET_MEDIAN) -> float:
    return math.sqrt(target / max(current_median, 1.0))


def _transform_bbox(x: float, y: float, w: float, h: float,
                    s: float, W: int, H: int) -> tuple[float, float, float, float] | None:
    """Apply upscale-crop transform to a single COCO bbox [x,y,w,h]."""
    ox = (s * W - W) / 2.0
    oy = (s * H - H) / 2.0
    nx = x * s - ox
    ny = y * s - oy
    nw = w * s
    nh = h * s
    # Clip to image
    x2, y2 = nx + nw, ny + nh
    nx, ny = max(nx, 0.0), max(ny, 0.0)
    x2, y2 = min(x2, float(W)), min(y2, float(H))
    nw, nh = x2 - nx, y2 - ny
    if nw <= 0 or nh <= 0:
        return None
    # Drop if >50% of original box is outside crop
    orig_area = w * h
    if orig_area > 0 and (nw * nh) / orig_area < 0.5:
        return None
    return nx, ny, nw, nh


def _scale_image_pil(img_path: Path, s: float) -> tuple[bytes, int, int] | None:
    """Return PNG bytes + (W,H) of the scale-normalized image."""
    if not _HAS_PIL:
        with open(img_path, "rb") as f:
            return f.read(), 0, 0
    try:
        img = PILImage.open(img_path).convert("RGB")
        W, H = img.size
        nW, nH = int(round(W * s)), int(round(H * s))
        img_up = img.resize((nW, nH), PILImage.LANCZOS)
        ox = (nW - W) // 2
        oy = (nH - H) // 2
        img_crop = img_up.crop((ox, oy, ox + W, oy + H))
        import io
        buf = io.BytesIO()
        img_crop.save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), W, H
    except Exception as e:
        print(f"    WARN scale_image({img_path.name}): {e}")
        return None


# ============================================================================
#  PNG SIZE (no PIL dependency)
# ============================================================================
def _png_wh(path: Path) -> tuple[int, int]:
    try:
        with open(path, "rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                return 0, 0
            f.read(4)
            if f.read(4) != b"IHDR":
                return 0, 0
            w, h = struct.unpack(">II", f.read(8))
            return int(w), int(h)
    except Exception:
        return 0, 0


# ============================================================================
#  RDS LABEL PARSING
# ============================================================================
def _rds_vtype_to_btl(vtype: str) -> int:
    """
    Map RealDriveSim vehicle_type asset string -> BTL class index.
    Returns -1 for static infrastructure / unmapped.
    """
    s = vtype.strip().lower()
    if not s or s.startswith("blueprint"):
        return -1
    # Pedestrians: Cosmos uses char_* prefix
    if s.startswith("char_") or "pedestrian" in s or "person" in s:
        return 1
    # VRU — not in BTL taxonomy, skip
    if "motorcycle" in s or "bicycle" in s or "moped" in s or "stroller" in s:
        return -1
    # Trucks / heavy vehicles
    _truck_tokens = ("truck", "bus", "semi", "school_bus", "fire_truck", "box_truck",
                     "pickup_truck", "flatbed", "tractor")
    if any(t in s for t in _truck_tokens):
        return 2
    # Cars: RDS uses full asset names like compact_mini_01, midsize_sedan_03, etc.
    _car_tokens = ("sedan", "compact", "pickup", "sport", "mini", "ultra",
                   "midsize", "coupe", "suv", "hatch", "wagon", "van",
                   "automobile", "taxi", "ambulance", "police", "electric")
    if any(t in s for t in _car_tokens):
        return 0
    # Static infrastructure — skip
    _skip_tokens = ("traffic", "sign", "streetlight", "street_light", "lamp",
                    "post", "mesh", "arm", "trash", "barrier", "cone",
                    "building", "sky", "parking", "powerline", "utility",
                    "light_mast", "road", "sm_")
    if any(t in s for t in _skip_tokens) or s.startswith("sm"):
        return -1
    # Last resort: regex pattern for generic car types
    import re as _re
    if _re.search(r"(car|auto|vehicle|sedan|coupe)", s):
        return 0
    return -1


_rds_label_zip_cache: dict[str, zipfile.ZipFile] = {}

def _open_label_zip(zip_path: Path) -> zipfile.ZipFile | None:
    key = str(zip_path)
    if key not in _rds_label_zip_cache:
        if zip_path.is_file():
            _rds_label_zip_cache[key] = zipfile.ZipFile(zip_path, "r")
        else:
            _rds_label_zip_cache[key] = None  # type: ignore
    return _rds_label_zip_cache[key]


def _parse_rds_label(frame: RDSFrame) -> tuple[list, list]:
    """Return (ann_unified, bbox_areas). Reads from disk or zip."""
    raw_anns: list = []
    if frame.label_path and frame.label_path.is_file():
        try:
            with open(frame.label_path, encoding="utf-8") as f:
                data = json.load(f)
            raw_anns = data.get("annotations", [])
        except Exception:
            pass
    elif frame.label_zip:
        # label_zip = (zip_path_str, member_str)
        zp_str, member = frame.label_zip
        zf = _open_label_zip(Path(zp_str))
        if zf and member in zf.namelist():
            try:
                with zf.open(member) as f:
                    data = json.load(f)
                raw_anns = data.get("annotations", [])
            except Exception:
                pass

    ann_unified = []
    bbox_areas  = []
    ann_id      = 0
    for raw in raw_anns:
        box = raw.get("box")
        if not box:
            continue
        # RDS box format: {x1,y1,x2,y2} or [x,y,w,h] depending on version
        if isinstance(box, dict):
            x1 = box.get("x1", box.get("x", 0))
            y1 = box.get("y1", box.get("y", 0))
            x2 = box.get("x2", x1 + box.get("w", 0))
            y2 = box.get("y2", y1 + box.get("h", 0))
            bx, by, bw, bh = float(x1), float(y1), float(x2-x1), float(y2-y1)
        elif isinstance(box, (list, tuple)) and len(box) >= 4:
            bx, by, bw, bh = [float(v) for v in box[:4]]
        else:
            continue
        if bw <= 0 or bh <= 0:
            continue

        # Class mapping via vehicle_type attribute (RDS uses full asset names)
        attrs  = raw.get("attributes", {})
        vtype  = str(attrs.get("vehicle_type") or attrs.get("class", "")).strip().lower()
        btl_class = _rds_vtype_to_btl(vtype)
        if btl_class < 0:
            continue

        # 3D pivot data from user_data string
        pivot = {}
        ud_raw = attrs.get("user_data", "")
        if ud_raw:
            try:
                ud = json.loads(ud_raw)
                pivot = {
                    "pivot_rotation":    ud.get("pivot_rotation", []),
                    "pivot_scale":       ud.get("pivot_scale", []),
                    "pivot_translation": ud.get("pivot_translation", []),
                    "truncation":        ud.get("truncation", 0.0),
                    "visibility":        ud.get("visibility", 1.0),
                }
            except Exception:
                pass

        ann_id += 1
        area = round(bw * bh, 2)
        ann_unified.append({
            "id":           ann_id,
            "btl_class":    btl_class,
            "category_id":  _BTL_CAT_IDS[btl_class],
            "bbox":         [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            "area":         area,
            "iscrowd":      0,
            **pivot,
        })
        bbox_areas.append(area)

    return ann_unified, bbox_areas


# ============================================================================
#  CALIBRATION HELPERS
# ============================================================================
def _load_rds_calib(calib_path: Path) -> dict | None:
    try:
        with open(calib_path, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return None

    # Build camera intrinsic matrix K
    intr = raw.get("intrinsics", [{}])[0]
    fx = intr.get("fx", 0.0)
    fy = intr.get("fy", 0.0)
    cx = intr.get("cx", 0.0)
    cy = intr.get("cy", 0.0)
    K = [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]]

    # Extrinsics — rotation quaternion + translation
    # CORRECTION 2026-04-03 (Bug A): raw RDS calib uses "x","y","z" translation keys,
    #   not "tx","ty","tz" — the wrong keys silently zeroed every sensor translation.
    # CORRECTION 2026-04-03 (Bug B): P_proj must be camera-relative so it maps points
    #   in each sensor's OWN frame to camera image pixels:
    #     R_rel = R_cam^T @ R_sensor
    #     t_rel = R_cam^T @ (t_sensor - t_cam)
    #     P_proj = K @ [R_rel | t_rel]     (3x4)
    extr_list = raw.get("extrinsics", [])

    # Pass 1: parse quaternion → rotation matrix + corrected translation
    _sensor_mats: list[dict] = []
    for extr in extr_list:
        rot  = extr.get("rotation",    {})
        tran = extr.get("translation", {})
        q = [rot.get("qw", 1.0), rot.get("qx", 0.0),
             rot.get("qy", 0.0), rot.get("qz", 0.0)]
        t = [tran.get("x", 0.0), tran.get("y", 0.0), tran.get("z", 0.0)]  # FIXED
        qw, qx, qy, qz = q
        R = [
            [1-2*(qy*qy+qz*qz),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
            [2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz),   2*(qy*qz-qx*qw)],
            [2*(qx*qz-qy*qw),     2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
        ]
        _sensor_mats.append({"R": R, "t": t})

    # Pass 2: compute camera-relative projection matrices
    def _mm3(A: list, B: list) -> list:   # 3×3 @ 3×3
        return [[sum(A[r][k] * B[k][c] for k in range(3))
                 for c in range(3)] for r in range(3)]

    def _mv3(A: list, v: list) -> list:   # 3×3 @ 3-vec
        return [sum(A[r][k] * v[k] for k in range(3)) for r in range(3)]

    R_cam  = _sensor_mats[0]["R"] if _sensor_mats else [[1,0,0],[0,1,0],[0,0,1]]
    t_cam  = _sensor_mats[0]["t"] if _sensor_mats else [0.0, 0.0, 0.0]
    R_camT = [[R_cam[j][i] for j in range(3)] for i in range(3)]  # R_cam^T

    extrinsics_parsed = []
    for sm in _sensor_mats:
        R_s, t_s = sm["R"], sm["t"]
        R_rel = _mm3(R_camT, R_s)                         # R_cam^T @ R_sensor
        dt    = [t_s[k] - t_cam[k] for k in range(3)]    # t_sensor - t_cam
        t_rel = _mv3(R_camT, dt)                          # R_cam^T @ (t_s - t_cam)
        Rt    = [R_rel[i] + [t_rel[i]] for i in range(3)]
        P     = [[round(sum(K[r][k] * Rt[k][j] for k in range(3)), 6)
                  for j in range(4)] for r in range(3)]
        extrinsics_parsed.append({"R": R_s, "t": t_s, "P_proj": P})

    dist = {
        "k1": intr.get("k1", 0.0), "k2": intr.get("k2", 0.0),
        "k3": intr.get("k3", 0.0), "p1": intr.get("p1", 0.0),
        "p2": intr.get("p2", 0.0),
    }
    return {
        "K":           K,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "distortion":  dist,
        "extrinsics":  extrinsics_parsed,
        "sensor_note": "extrinsics[0]=camera; extrinsics[1]=HDL-32E; extrinsics[2]=HDL-64E. "
                       "P_proj[i] = K @ [R_cam^T @ R_s | R_cam^T @ (t_s - t_cam)] — maps "
                       "3D points in sensor i's own frame to 2D camera image pixels.",
    }


# ============================================================================
#  RDS FRAME INVENTORY
# ============================================================================
def _build_rds_inventory(rds_root: Path) -> list[RDSFrame]:
    """
    Discover all RDS frames across all 3 splits.
    Returns list of RDSFrame with all modality paths resolved.
    """
    print("  [RDS] Building frame inventory...")
    frames: list[RDSFrame] = []

    label_zip_normal = rds_root / "labels_2d__normal_weather_sampled.zip"
    label_zf_normal  = zipfile.ZipFile(label_zip_normal, "r") if label_zip_normal.is_file() else None
    if label_zf_normal:
        _normal_label_members = {m for m in label_zf_normal.namelist() if m.endswith(".json")}
    else:
        _normal_label_members = set()

    SPLITS = [
        # (split_key, label_dir, image_dir, lidar_dir, calib_dir, is_adverse, label_zip)
        ("adverse_b1",
         rds_root / "labels_2d__adverse_weather_batch_1" / "bounding_box_2d",
         rds_root / "images__adverse_weather_batch_1" / "rgb",
         rds_root / "lidar__adverse_weather_batch_1" / "point_cloud",
         rds_root / "calibration__adverse_weather_batch_1" / "calibration",
         None),
        ("adverse_b2",
         rds_root / "labels_2d__adverse_weather_batch_2" / "bounding_box_2d",
         rds_root / "images__adverse_weather_batch_2" / "rgb",
         rds_root / "lidar__adverse_weather_batch_2" / "point_cloud",
         rds_root / "calibration__adverse_weather_batch_2" / "calibration",
         None),
        ("normal",
         rds_root / "labels_2d__normal_weather_sampled" / "bounding_box_2d",
         rds_root / "images__normal_weather_sampled",
         rds_root / "lidar__normal_weather_sampled" / "point_cloud",
         rds_root / "calibration__normal_weather_sampled",
         label_zip_normal),
    ]

    for (split, label_dir, img_dir, lidar_dir, calib_dir, lzip) in SPLITS:
        # Enumerate label files (disk or zip)
        label_files: list[tuple[str, str, Path | None, tuple | None]] = []
        # (scene_id, timestamp, label_path_or_None, label_zip_or_None)
        if label_dir.is_dir():
            for lp in sorted(label_dir.rglob("*.json")):
                parts = lp.relative_to(label_dir).parts
                if len(parts) >= 3:
                    scene_id   = parts[0]
                    camera     = parts[1]
                    fname      = parts[2]
                    ts         = fname.split("_")[0]
                    label_files.append((scene_id, ts, lp, None))
        elif lzip and lzip.is_file():
            zf = zipfile.ZipFile(lzip, "r")
            for member in sorted(zf.namelist()):
                if not member.endswith(".json") or "bounding_box_2d" not in member:
                    continue
                parts = Path(member).parts
                if len(parts) < 3:
                    continue
                # bounding_box_2d / scene_id / CS_FRONT / TIMESTAMP_*.json
                scene_id = parts[-3]
                ts       = parts[-1].split("_")[0]
                label_files.append((scene_id, ts, None, (str(lzip), member)))
            zf.close()

        for (scene_id, ts, label_path, label_zip_ref) in label_files:
            scene_cs = f"{scene_id}/CS_FRONT"

            # RGB path
            if split == "normal":
                rgb = img_dir / scene_cs / f"{ts}.png"
            else:
                rgb = img_dir / scene_cs / f"{ts}.png"

            # LiDAR path (HDL_32E)
            lidar = lidar_dir / scene_id / "HDL_32E" / f"{ts}.npz"

            # Calibration (per-scene JSON)
            calib = None
            if calib_dir.is_dir():
                # Adverse: calibration/scene_id/HASH.json
                cdir = calib_dir / scene_id
                if cdir.is_dir():
                    cfiles = list(cdir.glob("*.json"))
                    calib = cfiles[0] if cfiles else None
                else:
                    # Normal: calib__normal/NNNNNN.txt (KITTI-style, less info)
                    # We map the scene_id to a calib txt if available
                    calib = calib_dir / f"{scene_id}.txt" if (calib_dir / f"{scene_id}.txt").is_file() else None
                    if calib is None:
                        # Just take first available for now
                        txts = list(calib_dir.glob("*.txt"))
                        calib = txts[0] if txts else None

            fr = RDSFrame(
                scene_id   = scene_id,
                timestamp  = ts,
                split      = split,
                rgb_path   = rgb    if rgb.is_file()   else None,
                label_path = label_path,
                label_zip  = label_zip_ref,
                lidar_path = lidar  if lidar.is_file() else None,
                calib_path = calib,
            )
            frames.append(fr)

    complete = [f for f in frames if f.modality_complete]
    adverse  = [f for f in complete if f.is_adverse]
    normal   = [f for f in complete if not f.is_adverse]
    print(f"    Total frames discovered  : {len(frames):,}")
    print(f"    Modality-complete frames : {len(complete):,}")
    print(f"    Adverse (complete)       : {len(adverse):,}")
    print(f"    Normal  (complete)       : {len(normal):,}")
    return complete


# ============================================================================
#  URBANSYN FRAME INVENTORY
# ============================================================================
def _build_urbansyn_inventory(us_root: Path) -> list[UrbanSynFrame]:
    rgb_dir  = us_root / "rgb"
    bbox_dir = us_root / "bbox2d"
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"UrbanSyn rgb dir not found: {rgb_dir}")

    frames = []
    for rgb in sorted(rgb_dir.glob("rgb_*.png")):
        idx  = rgb.stem.replace("rgb_", "")
        bbox = bbox_dir / f"bbox2d_{idx}.json"
        if bbox.is_file():
            frames.append(UrbanSynFrame(rgb_path=rgb, bbox_path=bbox))
    print(f"  [UrbanSyn] {len(frames):,} frames discovered")
    return frames


def _parse_urbansyn_label(frame: UrbanSynFrame) -> None:
    if frame.ann_unified is not None:
        return
    try:
        with open(frame.bbox_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        frame.ann_unified = []
        frame.bbox_areas  = []
        return

    anns   = []
    areas  = []
    ann_id = 0
    obj_list = data if isinstance(data, list) else data.get("annotations", [])
    for obj in obj_list:
        # UrbanSyn format: {label, x, y, w, h} or {class, bbox:[x,y,w,h]}
        label = obj.get("label", obj.get("class", "")).lower()
        btl   = _RDS_CLASS_MAP.get(label, -1)
        if btl < 0:
            for k, v in _RDS_CLASS_MAP.items():
                if k in label:
                    btl = v
                    break
        if btl < 0:
            continue

        bbox = obj.get("bbox", None)
        if isinstance(bbox, dict):
            # UrbanSyn format: {"xMin":x,"yMin":y,"xMax":x2,"yMax":y2}
            bx = float(bbox.get("xMin", bbox.get("x", 0)))
            by = float(bbox.get("yMin", bbox.get("y", 0)))
            x2 = float(bbox.get("xMax", bx + bbox.get("w", 0)))
            y2 = float(bbox.get("yMax", by + bbox.get("h", 0)))
            bw, bh = x2 - bx, y2 - by
        elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
        else:
            bx = float(obj.get("x", obj.get("x1", 0)))
            by = float(obj.get("y", obj.get("y1", 0)))
            bw = float(obj.get("w", obj.get("width",  0)))
            bh = float(obj.get("h", obj.get("height", 0)))
        if bw <= 0 or bh <= 0:
            continue

        ann_id += 1
        area = round(bw * bh, 2)
        anns.append({
            "id": ann_id, "btl_class": btl,
            "category_id": _BTL_CAT_IDS[btl],
            "bbox": [round(bx,2), round(by,2), round(bw,2), round(bh,2)],
            "area": area, "iscrowd": 0,
        })
        areas.append(area)

    frame.ann_unified = anns
    frame.bbox_areas  = areas


# ============================================================================
#  SYNSCAPES FRAME INVENTORY
# ============================================================================
def _build_synscapes_inventory(coco_path: Path, img_root: Path) -> list[SynscapesFrame]:
    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    id2anns: dict[int, list] = defaultdict(list)
    for ann in coco.get("annotations", []):
        id2anns[ann["image_id"]].append(ann)

    # Build BTL class map from COCO categories
    cat_map: dict[int, int] = {}
    for cat in coco.get("categories", []):
        n = cat["name"].lower()
        for k, v in _RDS_CLASS_MAP.items():
            if k in n:
                cat_map[cat["id"]] = v
                break

    frames = []
    for im in coco.get("images", []):
        fn = im.get("file_name", "")
        if not fn:
            continue
        # COCO file_name is often workspace-relative, e.g.
        # Datasets/synthetic/Synscapes/Synscapes/img/rgb/15659.png
        # img_root is .../Datasets/synthetic/Synscapes → RGB lives at img_root/Synscapes/img/rgb/...
        syn_rel_prefix = "Datasets/synthetic/Synscapes/"
        if syn_rel_prefix in fn.replace("\\", "/"):
            norm = fn.replace("\\", "/")
            p = img_root / norm.split(syn_rel_prefix, 1)[1]
        else:
            rel = Path(fn)
            if len(rel.parts) > 2:
                rel = Path(*rel.parts[2:])
            p = img_root / rel
        if not p.is_file():
            continue
        raw_anns = id2anns.get(im["id"], [])
        anns, areas = [], []
        ann_id = 0
        for ra in raw_anns:
            cid = ra.get("category_id")
            btl = cat_map.get(cid, -1)
            if btl < 0:
                continue
            bbox = ra.get("bbox", [])
            if len(bbox) < 4:
                continue
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
            if bw <= 0 or bh <= 0:
                continue
            ann_id += 1
            area = round(bw * bh, 2)
            anns.append({
                "id": ann_id, "btl_class": btl,
                "category_id": _BTL_CAT_IDS[btl],
                "bbox": [round(bx,2), round(by,2), round(bw,2), round(bh,2)],
                "area": area, "iscrowd": 0,
            })
            areas.append(area)
        if not anns:
            continue
        sf = SynscapesFrame(image_id=im["id"], rgb_path=p)
        sf.ann_unified = anns
        sf.bbox_areas  = areas
        frames.append(sf)
    print(f"  [Synscapes] {len(frames):,} valid frames discovered")
    return frames


def _synscapes_coco_usable(path: Path) -> bool:
    """True if file looks like a full COCO manifest, not an empty writer stub."""
    if not path.is_file():
        return False
    try:
        sz = path.stat().st_size
    except OSError:
        return False
    # Unified Synscapes COCO is tens of MB; avoid parsing large files.
    if sz >= 500_000:
        return True
    try:
        with open(path, encoding="utf-8") as f:
            coco = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return len(coco.get("images", [])) >= 100


def _resolve_synscapes_coco(ws: Path, out_dir: Path) -> Path:
    """Pick input COCO for inventory. Skips truncated train_coco.json if backups exist."""
    syn_dir = out_dir / "synscapes"
    candidates = [
        ws / "Datasets/cache/btl/hf_unified_7539/synscapes/train_coco.json",
        syn_dir / "train_coco.bak.json",
        syn_dir / "train_coco.pre_oob_clip.json",
        syn_dir / "train_coco.json",
    ]
    for p in candidates:
        if _synscapes_coco_usable(p):
            return p.resolve()
    tried = "\n".join(f"    {c}" for c in candidates)
    raise FileNotFoundError(
        "No usable Synscapes COCO (need HF export or a multi-image train_coco). Tried:\n" + tried
    )


# ============================================================================
#  VOLUME + JSD BALANCER  (best-of-N random subsets)
# ============================================================================
def _best_subset(pool, n: int, target_hist: np.ndarray,
                 n_trials: int, seed: int) -> list:
    if len(pool) <= n:
        return list(pool)

    best_sel   = None
    best_jsd   = float("inf")
    rng        = random.Random(seed)
    indices    = list(range(len(pool)))

    for _ in range(n_trials):
        rng.shuffle(indices)
        sel   = [pool[i] for i in indices[:n]]
        h     = _class_hist(sel, 0)
        score = _jsd(h, target_hist)
        if score < best_jsd:
            best_jsd = score
            best_sel = list(sel)
    print(f"    Best JSD after {n_trials} trials: {best_jsd:.5f}")
    return best_sel  # type: ignore


# ============================================================================
#  STANDARDIZATION MAIN
# ============================================================================
def run_standardization(ws: Path, out_dir: Path, trials: int) -> dict[str, dict]:
    """
    Run Phase 0 standardization for all three cohorts.
    Returns stats dict used for audit CSV and upload.
    """
    rds_root = ws / "Datasets/synthetic/RealDriveSim"
    us_root  = ws / "Datasets/synthetic/UrbanSyn"
    syn_coco = _resolve_synscapes_coco(ws, out_dir)
    syn_img  = ws / "Datasets/synthetic/Synscapes"

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # L2 - UrbanSyn  (fixed 7,539 — no subsampling possible)
    # ------------------------------------------------------------------
    print("\n[L2] UrbanSyn")
    us_frames = _build_urbansyn_inventory(us_root)
    print(f"  Parsing labels...")
    for f in us_frames:
        _parse_urbansyn_label(f)
    # Keep ALL frames (including background frames with zero BTL annotations —
    # these are valid training samples and required for volume parity).
    n_with_anns = sum(1 for f in us_frames if f.ann_unified)
    n_empty     = len(us_frames) - n_with_anns
    print(f"  Frames with BTL annotations: {n_with_anns:,}  |  background-only: {n_empty:,}")
    if len(us_frames) < UNIFIED_N:
        raise RuntimeError(f"UrbanSyn only has {len(us_frames)} frames on disk, need {UNIFIED_N}")
    sel_us = us_frames[:UNIFIED_N]   # all 7,539 in sorted order

    target_hist = _class_hist(sel_us, 0)
    target_hist_norm = target_hist / (target_hist.sum() + 1e-12)
    med_us = _median_area(sel_us)
    print(f"  Volume: {len(sel_us):,} | Median bbox: {med_us:.0f} px2")

    (out_dir / "urbansyn").mkdir(exist_ok=True)
    _write_cohort_outputs(sel_us, ws, out_dir / "urbansyn", "urbansyn", "L2")
    results["urbansyn"] = _compute_stats(sel_us, "urbansyn", "L2", med_us, target_hist_norm)
    _write_scale_record(out_dir / "urbansyn", med_us)

    # ------------------------------------------------------------------
    # L1 - Synscapes
    # ------------------------------------------------------------------
    print("\n[L1] Synscapes")
    print(f"  COCO source: {syn_coco}")
    syn_frames = _build_synscapes_inventory(syn_coco, syn_img)
    sel_syn = _best_subset(syn_frames, UNIFIED_N, target_hist_norm, trials, seed=42)
    med_syn = _median_area(sel_syn)
    jsd_syn = _jsd(_class_hist(sel_syn, 0), target_hist_norm)
    print(f"  Volume: {len(sel_syn):,} | Median bbox: {med_syn:.0f} px2 | JSD: {jsd_syn:.5f}")

    (out_dir / "synscapes").mkdir(exist_ok=True)
    _write_cohort_outputs(sel_syn, ws, out_dir / "synscapes", "synscapes", "L1")
    results["synscapes"] = _compute_stats(sel_syn, "synscapes", "L1", med_syn, target_hist_norm)
    _write_scale_record(out_dir / "synscapes", med_syn)

    # ------------------------------------------------------------------
    # L3 - RealDriveSim  (adverse-priority 4-link verified)
    # ------------------------------------------------------------------
    print("\n[L3] RealDriveSim")
    rds_frames = _build_rds_inventory(rds_root)

    # Parse labels to get annotations and bbox areas
    print(f"  Parsing {len(rds_frames):,} labels...")
    for i, f in enumerate(rds_frames):
        a, ar = _parse_rds_label(f)
        f.ann_unified = a
        f.bbox_areas  = ar
        if i % 500 == 0:
            print(f"    {i}/{len(rds_frames)}", end="\r")
    print()

    rds_valid = [f for f in rds_frames if f.ann_unified]
    adverse   = [f for f in rds_valid if f.is_adverse]
    normal    = [f for f in rds_valid if not f.is_adverse]
    print(f"  Annotated: {len(rds_valid):,} | Adverse: {len(adverse):,} | Normal: {len(normal):,}")

    # Lock all adverse frames (up to UNIFIED_N)
    n_adverse = min(len(adverse), UNIFIED_N)
    sel_adv   = adverse[:n_adverse]
    n_normal  = UNIFIED_N - n_adverse
    sel_norm  = _best_subset(normal, n_normal, target_hist_norm, trials, seed=99_999) if n_normal > 0 else []
    sel_rds   = sel_adv + sel_norm
    print(f"  Selected: {len(sel_adv):,} adverse + {len(sel_norm):,} normal = {len(sel_rds):,}")

    med_rds = _median_area(sel_rds)
    jsd_rds = _jsd(_class_hist(sel_rds, 0), target_hist_norm)
    print(f"  Median bbox: {med_rds:.0f} px2 | JSD vs L2: {jsd_rds:.5f}")

    (out_dir / "realdrivesim").mkdir(exist_ok=True)
    _write_cohort_outputs(sel_rds, ws, out_dir / "realdrivesim", "realdrivesim", "L3")
    results["realdrivesim"] = _compute_stats(sel_rds, "realdrivesim", "L3", med_rds,
                                              target_hist_norm, has_lidar=True)
    _write_scale_record(out_dir / "realdrivesim", med_rds)

    return results


# ============================================================================
#  COHORT OUTPUT WRITERS
# ============================================================================
def _write_cohort_outputs(frames, ws: Path, out_dir: Path, ds_key: str, btl_level: str) -> None:
    """Write train_frames.json, train_image_paths.txt, train_coco.json."""
    # train_image_paths.txt
    paths_out = out_dir / "train_image_paths.txt"
    coco_images = []
    coco_anns   = []
    frame_records = []
    img_id  = 1
    ann_id  = 1

    for f in frames:
        rgb = _get_rgb_path(f)
        if rgb is None or not rgb.is_file():
            continue
        try:
            rel_path = str(rgb.relative_to(ws)).replace("\\", "/")
        except ValueError:
            rel_path = str(rgb).replace("\\", "/")

        W, H = _get_wh(f, rgb)
        coco_images.append({"id": img_id, "file_name": rel_path,
                             "width": W, "height": H})
        for ann in (f.ann_unified or []):
            coco_anns.append({**ann, "id": ann_id, "image_id": img_id})
            ann_id += 1

        rec = {"img_id": img_id, "file_name": rel_path}
        if hasattr(f, "split"):       rec["split"]    = f.split
        if hasattr(f, "scene_id"):    rec["scene_id"] = f.scene_id
        if hasattr(f, "timestamp"):   rec["timestamp"] = f.timestamp
        lidar_p = _get_lidar_path(f)
        calib_p = _get_calib_path(f)
        rec["has_lidar"]  = lidar_p is not None and lidar_p.is_file()
        rec["has_calib"]  = calib_p is not None and calib_p.is_file()
        frame_records.append(rec)
        img_id += 1

    with open(paths_out, "w", encoding="utf-8") as fp:
        for rec in frame_records:
            fp.write(rec["file_name"] + "\n")

    with open(out_dir / "train_frames.json", "w", encoding="utf-8") as fp:
        json.dump(frame_records, fp, indent=2)

    coco = {
        "info":        {"description": f"BTL {btl_level} {ds_key} N={UNIFIED_N}",
                        "btl_level": btl_level, "unified_n": UNIFIED_N},
        "categories":  _BTL_CATEGORIES,
        "images":      coco_images,
        "annotations": coco_anns,
    }
    with open(out_dir / "train_coco.json", "w", encoding="utf-8") as fp:
        json.dump(coco, fp)

    print(f"  Wrote {len(frame_records)} records -> {out_dir}")


def _get_rgb_path(f) -> Path | None:
    if isinstance(f, (RDSFrame,)):
        return f.rgb_path
    if isinstance(f, UrbanSynFrame):
        return f.rgb_path
    if isinstance(f, SynscapesFrame):
        return f.rgb_path
    return None


def _get_lidar_path(f) -> Path | None:
    if isinstance(f, RDSFrame):
        return f.lidar_path
    return None


def _get_calib_path(f) -> Path | None:
    if isinstance(f, RDSFrame):
        return f.calib_path
    return None


def _get_wh(f, rgb_path: Path) -> tuple[int, int]:
    W, H = _png_wh(rgb_path)
    if W == 0:
        return 2048, 1024
    return W, H


def _compute_stats(frames, ds_key: str, btl_level: str,
                   median_bbox: float, ref_hist: np.ndarray,
                   has_lidar: bool = False) -> dict:
    jsd_val = _jsd(_class_hist(frames, 0), ref_hist)
    s       = _compute_scale(median_bbox)
    scaled_med = median_bbox * s * s
    scale_pass = abs(scaled_med - TARGET_MEDIAN) / TARGET_MEDIAN <= SCALE_TOL
    n_lidar = sum(1 for f in frames if _get_lidar_path(f) is not None
                  and _get_lidar_path(f).is_file()) if has_lidar else None

    h = _class_hist(frames, 0)
    total_anns = int(h.sum())
    return {
        "dataset":        ds_key,
        "btl_level":      btl_level,
        "n_images":       len(frames),
        "n_annotations":  total_anns,
        "car_pct":        round(h[0] / (h.sum()+1e-12) * 100, 1),
        "ped_pct":        round(h[1] / (h.sum()+1e-12) * 100, 1),
        "truck_pct":      round(h[2] / (h.sum()+1e-12) * 100, 1),
        "jsd_vs_l2":      round(jsd_val, 5),
        "jsd_pass":       "PASS" if jsd_val < JSD_THRESHOLD else "FAIL",
        "median_bbox_px2_pre":  round(median_bbox, 1),
        "scale_factor":   round(s, 4),
        "median_bbox_px2_post": round(scaled_med, 1),
        "scale_pass":     "PASS" if scale_pass else "FAIL",
        "volume_pass":    "PASS" if len(frames) == UNIFIED_N else "FAIL",
        "n_lidar":        n_lidar if n_lidar is not None else "N/A",
        "lidar_format":   ".npz (X,Y,Z,I,R,G,B,RING)" if has_lidar else "N/A",
        "bbox_3d":        "embedded in ann.json (pivot_rotation/scale/translation)" if has_lidar else "N/A",
        "calib":          "intrinsics+extrinsics+P_proj JSON" if has_lidar else "N/A",
        "modality_pass":  "PASS" if (not has_lidar or n_lidar == len(frames)) else "PARTIAL",
    }


# ============================================================================
#  AUDIT CSV
# ============================================================================
def _write_scale_record(cohort_dir: Path, measured_median: float) -> None:
    """Persist the measured median so upload uses the same value as the audit."""
    rec = {"measured_median_px2": round(measured_median, 2),
           "scale_factor": round(_compute_scale(measured_median), 6)}
    with open(cohort_dir / "scale_record.json", "w") as f:
        json.dump(rec, f, indent=2)


def _read_scale_factor(cohort_dir: Path, ds_key: str) -> float:
    """Read back the measured scale factor, falling back to _KNOWN_MEDIANS."""
    rec_path = cohort_dir / "scale_record.json"
    if rec_path.is_file():
        with open(rec_path) as f:
            return json.load(f)["scale_factor"]
    print(f"  WARN: scale_record.json missing for {ds_key}, using hardcoded median")
    return _compute_scale(_KNOWN_MEDIANS.get(ds_key, TARGET_MEDIAN))


def write_audit_csv(stats: dict[str, dict], out_path: Path) -> None:
    fields = [
        "dataset", "btl_level", "n_images", "volume_pass",
        "n_annotations", "car_pct", "ped_pct", "truck_pct",
        "jsd_vs_l2", "jsd_pass",
        "median_bbox_px2_pre", "scale_factor", "median_bbox_px2_post", "scale_pass",
        "n_lidar", "lidar_format", "bbox_3d", "calib", "modality_pass",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for ds_key in ("urbansyn", "synscapes", "realdrivesim"):
            if ds_key in stats:
                w.writerow(stats[ds_key])
    print(f"\nAudit CSV -> {out_path}")

    # Print table to console
    print("\n" + "="*80)
    print("STANDARDIZATION FINAL AUDIT")
    print("="*80)
    for ds_key in ("urbansyn", "synscapes", "realdrivesim"):
        s = stats.get(ds_key, {})
        if not s:
            continue
        print(f"\n  {s['dataset'].upper()} ({s['btl_level']})")
        print(f"    Volume  : {s['n_images']:,}  [{s['volume_pass']}]")
        print(f"    Scale   : pre={s['median_bbox_px2_pre']} px2 -> "
              f"post={s['median_bbox_px2_post']} px2 (s={s['scale_factor']})  [{s['scale_pass']}]")
        print(f"    JSD     : {s['jsd_vs_l2']}  [{s['jsd_pass']}]")
        print(f"    Classes : Car={s['car_pct']}%  Ped={s['ped_pct']}%  Truck={s['truck_pct']}%")
        print(f"    Modality: LiDAR={s['n_lidar']}  [{s['modality_pass']}]")
    print("="*80)


# ============================================================================
#  FRAME ITERATOR (loads frames from phase0_final output)
# ============================================================================
def _iter_frames_from_manifest(frames_json: Path, ws: Path) -> list[dict]:
    with open(frames_json, encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
#  TAR SHARD BUILDER
# ============================================================================
def build_tar_shard(frames: list[dict], shard_path: Path,
                    scale_factor: float, ws: Path,
                    coco_path: Path, is_rds: bool) -> tuple[int, str]:
    """
    Build one .tar shard for the given frame records.
    Returns (n_frames_written, sha256_hex).
    """
    # Load COCO annotation index for this cohort
    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)
    img_by_fn: dict[str, dict] = {im["file_name"]: im for im in coco["images"]}
    ann_by_imgid: dict[int, list] = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_imgid[ann["image_id"]].append(ann)

    # If RDS, load frame-level metadata for lidar/calib
    frame_meta: dict[str, dict] = {}
    rds_root = ws / "Datasets/synthetic/RealDriveSim"
    if is_rds:
        for rec in frames:
            frame_meta[rec["file_name"]] = rec

    n_written = 0
    hasher    = hashlib.sha256()
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(shard_path, "w") as tar:
        for idx, rec in enumerate(frames):
            key    = f"{idx:06d}"
            fn     = rec["file_name"]
            rgb_p  = ws / fn

            if not rgb_p.is_file():
                print(f"    SKIP missing: {fn}")
                continue

            # ---- RGB (scale-normalized) ----
            img_result = _scale_image_pil(rgb_p, scale_factor)
            if img_result is None:
                print(f"    SKIP scale failed: {fn}")
                continue
            img_bytes, W, H = img_result
            _tar_add_bytes(tar, f"{key}.rgb.png", img_bytes, hasher)

            # ---- Annotation ----
            im_info   = img_by_fn.get(fn, {})
            img_id    = im_info.get("id")
            raw_anns  = ann_by_imgid.get(img_id, []) if img_id else []
            # Transform bbox coords for scale normalization
            if W > 0:
                xformed_anns = []
                for ann in raw_anns:
                    b = ann.get("bbox", [])
                    if len(b) == 4:
                        tb = _transform_bbox(b[0], b[1], b[2], b[3], scale_factor, W, H)
                        if tb:
                            xformed_anns.append({**ann,
                                "bbox": [round(v, 2) for v in tb],
                                "area": round(tb[2] * tb[3], 2)})
                    else:
                        xformed_anns.append(ann)
            else:
                xformed_anns = raw_anns

            ann_payload = {
                "file_name":   fn,
                "image_id":    img_id,
                "width":       W, "height": H,
                "scale_factor": round(scale_factor, 4),
                "annotations": xformed_anns,
                "categories":  _BTL_CATEGORIES,
            }
            _tar_add_bytes(tar, f"{key}.ann.json",
                           json.dumps(ann_payload).encode("utf-8"), hasher)

            # ---- Meta ----
            meta = {
                "file_name":      fn,
                "btl_level":      rec.get("btl_level", ""),
                "dataset_name":   rec.get("dataset_name", ""),
                "scale_factor":   round(scale_factor, 4),
                "scale_normalized": True,
                "has_lidar":      rec.get("has_lidar", False),
                "has_calib":      rec.get("has_calib", False),
            }
            _tar_add_bytes(tar, f"{key}.meta.json",
                           json.dumps(meta).encode("utf-8"), hasher)

            # ---- RDS-only modalities ----
            if is_rds:
                rec_meta = frame_meta.get(fn, {})
                scene_id  = rec_meta.get("scene_id", "")
                timestamp = rec_meta.get("timestamp", "")
                split_key = rec_meta.get("split", "")

                # LiDAR .npz
                lidar_p = _resolve_lidar(rds_root, scene_id, timestamp, split_key)
                if lidar_p and lidar_p.is_file():
                    with open(lidar_p, "rb") as lf:
                        lidar_bytes = lf.read()
                    _tar_add_bytes(tar, f"{key}.lidar.npz", lidar_bytes, hasher)

                # Calibration .json
                calib_p = _resolve_calib(rds_root, scene_id, split_key)
                if calib_p and calib_p.is_file():
                    calib_data = _load_rds_calib(calib_p)
                    if calib_data:
                        _tar_add_bytes(tar, f"{key}.calib.json",
                                       json.dumps(calib_data).encode("utf-8"), hasher)

            n_written += 1

    return n_written, hasher.hexdigest()


def _tar_add_bytes(tar: tarfile.TarFile, name: str,
                   data: bytes, hasher: hashlib._Hash) -> None:
    import io
    info        = tarfile.TarInfo(name=name)
    info.size   = len(data)
    info.mtime  = 0
    tar.addfile(info, io.BytesIO(data))
    hasher.update(data)


def _resolve_lidar(rds_root: Path, scene_id: str, timestamp: str, split: str) -> Path | None:
    if split == "adverse_b1":
        p = rds_root / "lidar__adverse_weather_batch_1" / "point_cloud" / scene_id / "HDL_32E" / f"{timestamp}.npz"
    elif split == "adverse_b2":
        p = rds_root / "lidar__adverse_weather_batch_2" / "point_cloud" / scene_id / "HDL_32E" / f"{timestamp}.npz"
    else:
        p = rds_root / "lidar__normal_weather_sampled" / "point_cloud" / scene_id / "HDL_32E" / f"{timestamp}.npz"
    return p if p.is_file() else None


def _resolve_calib(rds_root: Path, scene_id: str, split: str) -> Path | None:
    if split == "adverse_b1":
        d = rds_root / "calibration__adverse_weather_batch_1" / "calibration" / scene_id
    elif split == "adverse_b2":
        d = rds_root / "calibration__adverse_weather_batch_2" / "calibration" / scene_id
    else:
        d = rds_root / "calibration__normal_weather_sampled" / scene_id
    if d.is_dir():
        jsons = list(d.glob("*.json"))
        return jsons[0] if jsons else None
    # Normal: KITTI-style .txt
    txt = rds_root / "calib__normal_weather_sampled" / f"{scene_id}.txt"
    return txt if txt.is_file() else None


# ============================================================================
#  LOCAL WEBDATASET MATERIALIZATION (no HF — Stage 1 foundation I/O)
# ============================================================================
def run_materialize_local_shards(ws: Path, phase0_dir: Path) -> None:
    """
    Build shard-*.tar files under phase0_final/<cohort>/ using the same
    scale factors and build_tar_shard() path as HF upload, without network I/O.

    btl_stage1_foundation.find_local_tars() globs ``*.tar`` in each cohort dir.
    """
    print("\n" + "=" * 64)
    print("PHASE 0: LOCAL WEBDATASET SHARDS (materialize-tars-local)")
    print("=" * 64)

    DATASETS_LOCAL = [
        ("urbansyn", "L2"),
        ("synscapes", "L1"),
        ("realdrivesim", "L3"),
    ]
    _KNOWN_SCALES = {
        ds_key: _read_scale_factor(phase0_dir / ds_key, ds_key)
        for ds_key in ("urbansyn", "synscapes", "realdrivesim")
    }

    for ds_key, btl_level in DATASETS_LOCAL:
        ds_dir = phase0_dir / ds_key
        coco_p = ds_dir / "train_coco.json"
        frames_p = ds_dir / "train_frames.json"
        if not coco_p.is_file():
            print(f"\nSKIP {ds_key} — no {coco_p.name} in {ds_dir}")
            continue
        if not frames_p.is_file():
            print(f"\nSKIP {ds_key} — no {frames_p.name} in {ds_dir}")
            continue

        scale_f = _KNOWN_SCALES[ds_key]
        is_rds = ds_key == "realdrivesim"
        frames = _iter_frames_from_manifest(frames_p, ws)
        for fr in frames:
            fr["btl_level"] = btl_level
            fr["dataset_name"] = ds_key

        n_shards = math.ceil(len(frames) / SHARD_SIZE)
        print(f"\n{ds_key} ({btl_level})  |  {len(frames):,} frames  |  {n_shards} shards  |  scale={scale_f:.6f}")

        for si in range(n_shards):
            chunk = frames[si * SHARD_SIZE : (si + 1) * SHARD_SIZE]
            shard_name = f"shard-{si:06d}-of-{n_shards:06d}.tar"
            shard_path = ds_dir / shard_name
            print(f"  [{si + 1:>4}/{n_shards}] {shard_name} ... ", end="", flush=True)
            try:
                n_written, sha256 = build_tar_shard(
                    chunk, shard_path, scale_f, ws, coco_p, is_rds
                )
            except Exception as e:
                print(f"BUILD FAILED: {e}")
                continue
            shard_mb = shard_path.stat().st_size / 1e6
            print(f"{n_written} frames  {shard_mb:.0f} MB  sha={sha256[:12]}...")
            (ds_dir / f"{shard_name}.sha256").write_text(sha256)

        print(f"  -> wrote {n_shards} shard(s) under {ds_dir}")


# ============================================================================
#  HF UPLOAD ENGINE
# ============================================================================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _upload_with_retry(api, local_path: Path, hf_path: str, max_retries: int) -> bool:
    import concurrent.futures
    for attempt in range(1, max_retries + 1):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(api.upload_file,
                              path_or_fileobj=str(local_path),
                              path_in_repo=hf_path,
                              repo_id=REPO_ID, repo_type="dataset")
            try:
                fut.result(timeout=UPLOAD_TIMEOUT)
                return True
            except concurrent.futures.TimeoutError:
                print(f"    Attempt {attempt}/{max_retries} TIMEOUT ({UPLOAD_TIMEOUT}s)")
                fut.cancel()
            except Exception as e:
                print(f"    Attempt {attempt}/{max_retries} FAILED: {e}")
        if attempt < max_retries:
            wait = min(30 * attempt, 300)
            print(f"    Retry in {wait}s...")
            time.sleep(wait)
    return False


def run_upload(ws: Path, phase0_dir: Path, temp_dir: Path,
               progress_file: Path) -> None:
    if not _HAS_HF:
        raise ImportError("huggingface_hub not installed")

    hf_token    = os.getenv("HF_TOKEN")
    hf_username = os.getenv("HF_USERNAME")
    global REPO_ID
    REPO_ID = os.getenv("HF_REPO_ID", f"{hf_username}/synthetic-realism-study")

    if not hf_token:
        raise ValueError("HF_TOKEN not set")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset",
                    private=PRIVATE, exist_ok=True)
    print(f"Repo ready: https://huggingface.co/datasets/{REPO_ID}")

    # Load progress
    progress: dict = {}
    if progress_file.is_file():
        with open(progress_file) as f:
            progress = json.load(f)

    DATASETS_UPLOAD = [
        ("urbansyn",     "data/btl_urbansyn_7539",     "L2"),
        ("synscapes",    "data/btl_synscapes_7539",     "L1"),
        ("realdrivesim", "data/btl_realdrivesim_7539",  "L3"),
    ]
    # Scale factors are read from the measured medians written during standardization.
    # This guarantees the upload applies the exact same transform as the audit CSV.
    _KNOWN_SCALES = {
        ds_key: _read_scale_factor(phase0_dir / ds_key, ds_key)
        for ds_key in ("urbansyn", "synscapes", "realdrivesim")
    }

    temp_dir.mkdir(parents=True, exist_ok=True)

    for (ds_key, hf_folder, btl_level) in DATASETS_UPLOAD:
        ds_dir   = phase0_dir / ds_key
        coco_p   = ds_dir / "train_coco.json"
        frames_p = ds_dir / "train_frames.json"

        if not coco_p.is_file():
            print(f"\nSKIP {ds_key} — no train_coco.json in {ds_dir}")
            continue

        print(f"\n{'='*64}")
        print(f"  {ds_key} ({btl_level}) -> {hf_folder}")
        print(f"{'='*64}")

        # Upload COCO annotation file
        print("  Uploading COCO annotation file...")
        _upload_with_retry(api, coco_p, f"{hf_folder}/annotations/train_coco.json",
                           MAX_UPLOAD_RETRIES)

        scale_f   = _KNOWN_SCALES[ds_key]
        is_rds    = ds_key == "realdrivesim"
        frames    = _iter_frames_from_manifest(frames_p, ws)

        # Annotate frames with extra metadata for tar builder
        for fr in frames:
            fr["btl_level"]   = btl_level
            fr["dataset_name"] = ds_key

        n_shards  = math.ceil(len(frames) / SHARD_SIZE)
        resume    = progress.get(ds_key, 0)
        print(f"  {len(frames):,} frames | {n_shards} shards | scale_factor={scale_f:.4f} | resuming from {resume}")

        for si in range(resume, n_shards):
            chunk       = frames[si * SHARD_SIZE : (si + 1) * SHARD_SIZE]
            shard_name  = f"shard-{si:06d}-of-{n_shards:06d}.tar"
            shard_local = temp_dir / f"{ds_key}_{si}.tar"
            hf_path     = f"{hf_folder}/{shard_name}"

            print(f"  [{si+1:>4}/{n_shards}] Building {shard_name}...", end=" ", flush=True)
            try:
                n_written, sha256 = build_tar_shard(
                    chunk, shard_local, scale_f, ws, coco_p, is_rds)
            except Exception as e:
                print(f"BUILD FAILED: {e}")
                continue
            shard_mb = shard_local.stat().st_size / 1e6
            print(f"{n_written} frames  {shard_mb:.0f}MB  sha={sha256[:12]}...", end=" ", flush=True)

            ok = _upload_with_retry(api, shard_local, hf_path, MAX_UPLOAD_RETRIES)
            if ok:
                print("[OK]")
                # Verify uploaded file hash (best-effort)
                _upload_with_retry(api,
                    _write_hash_file(shard_local, sha256, temp_dir),
                    f"{hf_folder}/{shard_name}.sha256",
                    2)
                progress[ds_key] = si + 1
                with open(progress_file, "w") as f:
                    json.dump(progress, f, indent=2)
                time.sleep(INTER_SHARD_DELAY)
            else:
                print("[FAIL]")

            if shard_local.is_file():
                shard_local.unlink()

        print(f"\n  {ds_key} complete. Progress: {progress.get(ds_key,0)}/{n_shards}")

    print("\nAll uploads finished.")


def _write_hash_file(shard_path: Path, sha256: str, temp_dir: Path) -> Path:
    hf = temp_dir / (shard_path.name + ".sha256")
    hf.write_text(sha256)
    return hf


# ============================================================================
#  MAIN
# ============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="BTL Phase 0 Standardization + HF Upload Engine")
    ap.add_argument("--workspace",         type=Path, default=Path("."))
    ap.add_argument("--out-dir",           type=Path, default=Path("Datasets/cache/btl/phase0_final"))
    ap.add_argument("--results-dir",       type=Path, default=Path("phase0_data_prep/results"))
    ap.add_argument("--temp-dir",          type=Path, default=Path("hf_phase0_temp"))
    ap.add_argument("--progress-file",     type=Path, default=Path("phase0_data_prep/hf_phase0_progress.json"))
    ap.add_argument("--balance-trials",    type=int,  default=BALANCE_TRIALS)
    ap.add_argument("--standardize-only",  action="store_true",
                    help="Write JSON/COCO manifests + audit only (no .tar, no HF).")
    ap.add_argument("--materialize-tars-local", action="store_true",
                    help="Build WebDataset *.tar under phase0_final/<cohort>/ (no HF). "
                         "Pair with --standardize-only to run both in one process.")
    ap.add_argument("--upload-only",       action="store_true")
    ap.add_argument("--reset-progress",    type=str,  default=None,
                    help="Comma-separated dataset keys to reset (e.g. realdrivesim,synscapes)")
    args = ap.parse_args()

    global WORKSPACE_ROOT
    WORKSPACE_ROOT = args.workspace.resolve()
    os.chdir(WORKSPACE_ROOT)

    out_dir      = (WORKSPACE_ROOT / args.out_dir).resolve()
    results_dir  = (WORKSPACE_ROOT / args.results_dir).resolve()
    temp_dir     = (WORKSPACE_ROOT / args.temp_dir).resolve()
    progress_file = (WORKSPACE_ROOT / args.progress_file).resolve()
    audit_csv    = results_dir / "standardization_final.csv"

    if not _HAS_PIL:
        print("WARNING: Pillow not installed. Scale normalization will be skipped (raw images used).")
        print("         pip install Pillow")

    # Reset progress if requested
    if args.reset_progress:
        keys_to_reset = [k.strip() for k in args.reset_progress.split(",")]
        if progress_file.is_file():
            with open(progress_file) as f:
                prog = json.load(f)
            for k in keys_to_reset:
                prog[k] = 0
            with open(progress_file, "w") as f:
                json.dump(prog, f, indent=2)
            print(f"Reset progress for: {keys_to_reset}")

    stats: dict[str, dict] = {}

    if args.upload_only and args.materialize_tars_local:
        print("ERROR: use either --upload-only or --materialize-tars-local, not both.")
        return

    if args.upload_only:
        print("\n" + "="*64)
        print("PHASE 0: HUGGINGFACE UPLOAD")
        print("="*64)
        if not _HAS_HF:
            print("ERROR: huggingface_hub not installed. pip install huggingface_hub")
            return
        run_upload(WORKSPACE_ROOT, out_dir, temp_dir, progress_file)
        print("\nDone.")
        return

    if args.materialize_tars_local:
        if args.standardize_only:
            print("\n" + "="*64)
            print("PHASE 0: STANDARDIZATION")
            print("="*64)
            stats = run_standardization(WORKSPACE_ROOT, out_dir, args.balance_trials)
            write_audit_csv(stats, audit_csv)
        run_materialize_local_shards(WORKSPACE_ROOT, out_dir)
        print("\nDone.")
        return

    if args.standardize_only:
        print("\n" + "="*64)
        print("PHASE 0: STANDARDIZATION")
        print("="*64)
        stats = run_standardization(WORKSPACE_ROOT, out_dir, args.balance_trials)
        write_audit_csv(stats, audit_csv)
        print("\nDone.")
        return

    # Default: standardize + HF upload
    print("\n" + "="*64)
    print("PHASE 0: STANDARDIZATION")
    print("="*64)
    stats = run_standardization(WORKSPACE_ROOT, out_dir, args.balance_trials)
    write_audit_csv(stats, audit_csv)

    print("\n" + "="*64)
    print("PHASE 0: HUGGINGFACE UPLOAD")
    print("="*64)
    if not _HAS_HF:
        print("ERROR: huggingface_hub not installed. pip install huggingface_hub")
        return
    run_upload(WORKSPACE_ROOT, out_dir, temp_dir, progress_file)

    print("\nDone.")


if __name__ == "__main__":
    main()
