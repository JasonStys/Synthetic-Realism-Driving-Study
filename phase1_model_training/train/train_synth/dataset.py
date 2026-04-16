# -*- coding: utf-8 -*-
"""
dataset.py — BTL Phase 1 WebDataset loader with level-specific simulation physics.

Level physics:
  L1 (Synscapes)     — strict linear exposure (PBR baseline, no tonemapping)
  L2 (UrbanSyn)      — Drago tonemapper (bias=0.85) for foggy/hazy scene preservation
  L3 (RealDriveSim)  — 4-link multi-modal: RGB + LiDAR(.npz) synchronized from TAR

TAR sample keys (written by btl_phase0_engine.py):
  {key}.rgb.png    {key}.ann.json    {key}.meta.json
  {key}.lidar.npz  {key}.calib.json  (L3 only)
"""

from __future__ import annotations

import io
import json
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader

_CLASS_IDS = {1: 1, 2: 2, 3: 3}   # COCO category_id -> 1=car, 2=ped, 3=truck (0 reserved for PyTorch Background)

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Level-specific simulation physics
# ---------------------------------------------------------------------------

def _linear_exposure(img_np: np.ndarray) -> np.ndarray:
    """
    L1 (Synscapes): Strict linear exposure — clamp [0,1], no curve.
    PBR renders are already in linear light; we just enforce the range.
    """
    return np.clip(img_np, 0.0, 1.0)


def _drago_tonemap(img_np: np.ndarray, bias: float = 0.85) -> np.ndarray:
    """
    L2 (UrbanSyn): Drago logarithmic tonemapper.
    Preserves semantic detail in overexposed foggy/hazy synthetic scenes.

    Formula (Drago 2003):
        L_d = L_max / (log10(L_max + 1)) * log(L + 1) / log(2 + 8*(L/L_max)^(log(b)/log(0.5)))

    Applied per-channel after converting to luminance-relative float.
    """
    img_np = img_np.astype(np.float32)
    L_max  = max(img_np.max(), 1e-6)
    L_w    = img_np / L_max                              # normalize to [0,1]

    log_b  = np.log(bias) / np.log(0.5)                 # bias exponent
    denom  = np.log10(L_max + 1)
    numer  = np.log(L_w + 1)
    adapt  = np.log(2.0 + 8.0 * (L_w ** log_b))

    L_d = (L_max / max(denom, 1e-6)) * (numer / np.maximum(adapt, 1e-6))
    L_d = np.nan_to_num(L_d, nan=0.0, posinf=1.0, neginf=0.0)  # AMP-safe: prevent NaN gradient collapse
    return np.clip(L_d, 0.0, 1.0)


def _apply_level_physics(img_np: np.ndarray, level: str) -> np.ndarray:
    """Route to the correct physics pipeline based on BTL level."""
    if level == "L1":
        return _linear_exposure(img_np)
    elif level == "L2":
        return _drago_tonemap(img_np, bias=0.85)
    else:   # L3 — adverse weather, no additional tonemapping (preserve raw appearance)
        return np.clip(img_np, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Letterbox Resize (Aspect-ratio preserving)
# ---------------------------------------------------------------------------

def _letterbox(
    img: Image.Image,
    target_size: tuple[int, int],
) -> tuple[Image.Image, float, int, int]:
    """
    Resize image while preserving aspect ratio and adding padding (Letterbox).
    target_size: (H, W)
    Returns: (padded_img, scale, offset_x, offset_y)
    """
    w, h    = img.size
    th, tw  = target_size
    scale   = min(tw / w, th / h)
    nw, nh  = int(w * scale), int(h * scale)
    
    img_resized = img.resize((nw, nh), Image.BILINEAR)
    padded_img  = Image.new("RGB", (tw, th), (0, 0, 0))
    
    offset_x = (tw - nw) // 2
    offset_y = (th - nh) // 2
    
    padded_img.paste(img_resized, (offset_x, offset_y))
    return padded_img, scale, offset_x, offset_y


# ---------------------------------------------------------------------------
# Sample decoder
# ---------------------------------------------------------------------------

def _decode_sample(
    sample: dict,
    target_size: tuple[int, int],
    level: str,
    verified_ids: Optional[set[str]] = None,
) -> Optional[dict]:
    """
    Decode a raw WebDataset sample into tensors.
    Applies level-specific physics to the RGB image before normalization.
    Returns None if verification fails (L3 only).
    """
    if verified_ids is not None:
        # WebDataset keys are usually the filename without extension (e.g., '000000')
        key = sample.get("__key__")
        if key not in verified_ids:
            return None

    # --- RGB ---
    img = Image.open(io.BytesIO(sample["rgb.png"])).convert("RGB")
    img, scale, ox, oy = _letterbox(img, target_size)

    img_np = np.array(img, dtype=np.float32) / 255.0   # [th, tw, 3]
    
    # NaN Shield: sanitise pixels before level-specific physics or normalization
    if not np.isfinite(img_np).all():
        img_np = np.nan_to_num(img_np, nan=0.0, posinf=1.0, neginf=0.0)

    img_np = _apply_level_physics(img_np, level)
    img_t  = TF.normalize(
        torch.from_numpy(img_np).permute(2, 0, 1),
        IMG_MEAN, IMG_STD,
    )

    # --- Annotations ---
    ann = json.loads(sample["ann.json"])
    boxes, labels = [], []
    for a in ann.get("annotations", []):
        cat = a.get("category_id", -1)
        if cat not in _CLASS_IDS:
            continue
        x, y, w, h = a["bbox"]
        # Apply scaling and offset from letterbox
        x1, y1 = x * scale + ox, y * scale + oy
        x2, y2 = (x + w) * scale + ox, (y + h) * scale + oy
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(_CLASS_IDS[cat])

    boxes_t  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
    labels_t = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long)

    # --- LiDAR (L3 only) ---
    lidar_t = None
    if "lidar.npz" in sample:
        buf  = np.load(io.BytesIO(sample["lidar.npz"]))
        keys = list(buf.keys())
        # Support three layouts:
        #   "xyz"  — pre-processed [N, 3] float32 array + optional "feat"
        #   flat   — homogeneous float32 array  [N, C]
        #   struct — RDS structured dtype e.g. [('X','f4'),('Y','f4'),'Z','INTENSITY',...]
        #            .astype(np.float32) crashes on structured dtypes (Bug fix 2026-04-03)
        if "xyz" in keys:
            xyz  = buf["xyz"].astype(np.float32)
            feat = buf.get("feat", np.zeros((xyz.shape[0], 4), np.float32))
            pts  = np.concatenate([xyz, feat], axis=1)
        else:
            arr = buf[keys[0]]
            if arr.dtype.names is not None:
                # RDS native structured array — manually stack geometry + colour fields
                _RDS_FIELDS = ["X", "Y", "Z", "INTENSITY", "R", "G", "B"]
                cols = [arr[f].astype(np.float32)
                        for f in _RDS_FIELDS if f in arr.dtype.names]
                pts = np.stack(cols, axis=1)          # [N, 7]
            else:
                pts = arr.astype(np.float32)          # already homogeneous
        lidar_t = torch.from_numpy(pts)   # [N, 7]

    meta = json.loads(sample.get("meta.json", "{}"))
    meta["level"] = level   # ensure level is always in meta

    return {
        "image":  img_t,
        "boxes":  boxes_t,
        "labels": labels_t,
        "lidar":  lidar_t,
        "meta":   meta,
    }


def _collate(batch: list[dict]) -> dict:
    # Filter out None samples (dropped by L3 verification gate)
    batch = [b for b in batch if b is not None]
    if not batch:
        return {
            "images": torch.zeros((0, 3, 1, 1), dtype=torch.float32),
            "boxes": [],
            "labels": [],
            "lidar": [],
            "meta": []
        }

    return {
        "images":  torch.stack([b["image"] for b in batch]),
        "boxes":   [b["boxes"]  for b in batch],
        "labels":  [b["labels"] for b in batch],
        "lidar":   [b["lidar"]  for b in batch],
        "meta":    [b["meta"]   for b in batch],
    }


# ---------------------------------------------------------------------------
# Loader factory
# ---------------------------------------------------------------------------

def make_loader(
    tar_paths:      list[str],
    target_size:    tuple[int, int],
    level:          str,
    batch_size:     int,
    num_workers:    int = 4,
    shuffle_buffer: int = 1000,
) -> DataLoader:
    """
    Build a WebDataset streaming DataLoader with DDP node-splitting.

    tar_paths   : local shard paths (btl_phase0_engine output)
    target_size : (H, W) to resize images to
    level       : "L1" | "L2" | "L3" — selects physics pipeline
    """
    # L3 Verification Gate: Load verified IDs if they exist in the cohort directory
    verified_ids = None
    if level == "L3" and tar_paths:
        try:
            from pathlib import Path
            # Assume verified_annotations.json is sibling to the TAR shard folder
            # or in the parent (Datasets/cache/btl/phase0_final/L3/)
            shard_dir = Path(tar_paths[0]).parent
            va_path   = shard_dir / "verified_annotations.json"
            if not va_path.exists(): # Fallback for RDS structure
               va_path = shard_dir.parent / "L3" / "verified_annotations.json"

            if va_path.exists():
                import json as _json
                va = _json.loads(va_path.read_bytes())
                verified_ids = {
                    a["image_id"] if isinstance(a["image_id"], str) else f"{a['image_id']:06d}"
                    for a in va["annotations"]
                    if a.get("m1m2_verified", False)
                }
                # Log only on main process (inferred by world_size later, but safe to import log here if added)
                # print(f"[L3 GATE] Loaded {len(verified_ids)} verified IDs from {va_path.name}")
        except Exception:
            pass

    dataset = (
        wds.WebDataset(tar_paths, nodesplitter=wds.split_by_node, shardshuffle=True)
        .shuffle(shuffle_buffer)
        .map(lambda s: _decode_sample(s, target_size, level, verified_ids=verified_ids))
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
