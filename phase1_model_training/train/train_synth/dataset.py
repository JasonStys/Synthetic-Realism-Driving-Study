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
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from pathlib import Path
from collections import defaultdict
import logging

log = logging.getLogger(__name__)

_CLASS_IDS = {
    1: 1,   # Car        -> Car
    2: 2,   # Pedestrian -> Pedestrian
    3: 3,   # Truck      -> Truck
}

_HAS_LOGGED_SAMPLE = False


# ---------------------------------------------------------------------------
# Level-specific simulation physics
# ---------------------------------------------------------------------------

def _drago_tonemap(img_np: np.ndarray, bias: float = 0.85) -> np.ndarray:
    """
    Drago logarithmic tonemapper.
    Preserves semantic detail in overexposed foggy/hazy synthetic scenes.
    Formula (Drago 2003):
        L_d = L_max / (log10(L_max + 1)) * log(L + 1) / log(2 + 8*(L/L_max)^(log(b)/log(0.5)))
    """
    img_np = img_np.astype(np.float32)
    L_max  = max(img_np.max(), 1e-6)
    L_w    = img_np / L_max
    
    log_b  = np.log(bias) / np.log(0.5)
    denom  = np.log10(L_max + 1)
    numer  = np.log(L_w + 1)
    adapt  = np.log(2.0 + 8.0 * (L_w ** log_b))

    L_d = (L_max / max(denom, 1e-6)) * (numer / np.maximum(adapt, 1e-6))
    L_d = np.nan_to_num(L_d, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(L_d, 0.0, 1.0)


def _apply_level_physics(img_np: np.ndarray, level: str) -> np.ndarray:
    """Route to the correct physics pipeline based on BTL level."""
    if level == "L1":
        # Final Parity Update: Pull tonemapped/sRGB (Drago) instead of Linear
        return _drago_tonemap(img_np, bias=0.85)
    elif level == "L2":
        return _drago_tonemap(img_np, bias=0.85)
    else:   # L3 — adverse weather, no additional tonemapping (preserve raw appearance)
        return np.clip(img_np, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Sample decoder
# ---------------------------------------------------------------------------

def _decode_sample(
    sample: dict,
    target_size: tuple[int, int],
    level: str,
    verified_ids: Optional[set] = None,
    augmenter: Optional[object] = None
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
    
    # Season 2: Standardize image resolution to target_size
    orig_w, orig_h = img.size
    H, W = target_size
    img_final = img.resize((W, H), Image.BILINEAR)
    
    sx = W / orig_w
    sy = H / orig_h
    dx = dy = 0 

    img_np = np.array(img_final, dtype=np.float32) / 255.0
    
    # Season 2: Bridge domain gap via Level Physics (Tonemapping + Luminance)
    img_np = _apply_level_physics(img_np, level)

    img_t  = torch.from_numpy(img_np).permute(2, 0, 1)


    # --- Annotations ---
    # COCO-style: [{ "bbox": [x, y, w, h], "category_id": 1, ... }]
    try:
        ann = json.loads(sample["ann.json"])
    except (json.JSONDecodeError, TypeError):
        return None  # Corrupt sample

    # Season 2: Standardized BTL shards are 1=Car, 2=Ped, 3=Truck.

    # Handle variation: list of annotations vs single annotation dict (RDS) vs Nested Dict (UrbanSyn)
    if isinstance(ann, dict):
        if "annotations" in ann:
            ann = ann["annotations"]
        else:
            ann = [ann]
    elif not isinstance(ann, list):
        return None

    boxes, labels, meta_occ, meta_trunc = [], [], [], []
    global _HAS_LOGGED_SAMPLE
    debug_str = ""

    for a in ann:
        if not isinstance(a, dict): continue
        cat = a.get("category_id", -1)
        if cat not in _CLASS_IDS:
            continue
        
        # Synthetic box format is typically [x, y, w, h] in standardized BTL shards,
        # but some older or YOLO-formatted shards might use [cx, cy, w, h] normalized.
        bbox = a.get("bbox", [])
        if len(bbox) < 4: continue
        x, y, w, h = bbox
        
        # ROOT-CAUSE GEOMETRY FIX: Detect and convert YOLO-style vs COCO-style
        if x < 1.0 and y < 1.0 and w < 1.0 and h < 1.0:
            # Case A: Normalized [cx, cy, w, h]
            x1 = (x - w/2) * orig_w
            y1 = (y - h/2) * orig_h
            x2 = (x + w/2) * orig_w
            y2 = (y + h/2) * orig_h
        else:
            # Case B: Pixel-space [x, y, w, h]
            x1, y1 = float(x), float(y)
            x2, y2 = float(x + w), float(y + h)

        # Apply scaling and padding offsets (Standardized at target_size)
        x1_p, y1_p = x1 * sx + dx, y1 * sy + dy
        x2_p, y2_p = x2 * sx + dx, y2 * sy + dy
        
        if x2_p - x1_p < 2 or y2_p - y1_p < 2:
            continue
            
        boxes.append([x1_p, y1_p, x2_p, y2_p])
        
        # ROOT-CAUSE LABEL FIX: Standardize to 1-indexing (Car=1, Ped=2, Truck=3)
        # Shift 0-indexed categories (+1) to reserve 0 for Faster R-CNN background
        label = _CLASS_IDS.get(cat, 1)
        if cat == 0: label = 1 # Force shift
        labels.append(label)

        meta_occ.append(a.get("occlusion", 0))
        meta_trunc.append(a.get("truncation", 0.0))

    # STAMP: Faster R-CNN Strict Tensor Compliance
    target = {
        "boxes":  torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4), dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long),
        "occlusions": torch.tensor(meta_occ,   dtype=torch.float32) if meta_occ else torch.zeros(0, dtype=torch.float32),
        "truncations": torch.tensor(meta_trunc, dtype=torch.float32) if meta_trunc else torch.zeros(0, dtype=torch.long)
    }

    if augmenter is not None:
        img_t, target["boxes"] = augmenter(img_t, target["boxes"])
        
    # [STRICT HYGIENE] No ImageNet normalization in dataset. 
    # Outputs raw [0, 1] FloatTensor. Model handles normalization internally.
    # img_t = TF.normalize(img_t, IMG_MEAN, IMG_STD)

    # --- LiDAR (L3 only) ---
    lidar_t = None
    if "lidar.npz" in sample:
        buf  = np.load(io.BytesIO(sample["lidar.npz"]))
        keys = list(buf.keys())
        if "xyz" in keys:
            xyz  = buf["xyz"].astype(np.float32)
            feat = buf.get("feat", np.zeros((xyz.shape[0], 4), np.float32))
            pts  = np.concatenate([xyz, feat], axis=1)
        else:
            arr = buf[keys[0]]
            if arr.dtype.names is not None:
                _RDS_FIELDS = ["X", "Y", "Z", "INTENSITY", "R", "G", "B"]
                cols = [arr[f].astype(np.float32) for f in _RDS_FIELDS if f in arr.dtype.names]
                pts = np.stack(cols, axis=1)
            else:
                pts = arr.astype(np.float32)
        lidar_t = torch.from_numpy(pts)

    meta = json.loads(sample.get("meta.json", "{}"))
    meta["level"] = level

    return {
        "image":  img_t.clone(),
        "boxes":  target["boxes"].clone(),
        "labels": target["labels"].clone(),
        "occlusions": target["occlusions"].clone() if isinstance(target["occlusions"], torch.Tensor) else target["occlusions"],
        "truncations": target["truncations"].clone() if isinstance(target["truncations"], torch.Tensor) else target["truncations"],
        "lidar":  lidar_t,
        "meta":   meta,
    }

def _collate(batch: list[dict]) -> tuple[list[torch.Tensor], list[dict]]:
    """
    Season 2 Modernized Collate:
    Returns (List[Images], List[Targets]) to leverage Faster R-CNN's 
    native GeneralizedRCNNTransform and multi-scale jitter.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return [], []

    images = [b["image"].clone() for b in batch]
    targets = []
    
    for b in batch:
        # ROOT-CAUSE RESET: Force clean memory allocation to prevent pin_memory overlap crashes
        t = {
            "boxes":  b["boxes"].clone(), 
            "labels": b["labels"].clone(),
            "occlusions": b[ "occlusions"].clone() if isinstance(b["occlusions"], torch.Tensor) else b["occlusions"],
            "truncations": b["truncations"].clone() if isinstance(b["truncations"], torch.Tensor) else b["truncations"],
            "meta": b["meta"]
        }
        targets.append(t)

    # BTL Pixel Telemetry: Verify signal distribution
    global _HAS_LOGGED_SAMPLE
    if not _HAS_LOGGED_SAMPLE:
        try:
            imgs_stacked = torch.stack(images)
            print(f"\n[SIGNAL AUDIT] Synthetic Batch Mean: {imgs_stacked.mean():.4f}, Max: {imgs_stacked.max():.4f}")
            _HAS_LOGGED_SAMPLE = True
        except Exception:
            pass

    return images, targets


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
    pin_memory:     bool = True,
    persistent_workers: bool = True,
    steps_per_epoch: Optional[int] = None,
    augmenter:      Optional[object] = None,
    force_resampled: Optional[bool] = None,
) -> DataLoader:
    """
    Build a WebDataset streaming DataLoader with DDP node-splitting.

    tar_paths       : local shard paths (btl_phase0_engine output)
    target_size     : (H, W) to resize images to
    level           : "L1" | "L2" | "L3" — selects physics pipeline
    steps_per_epoch : if set, forces exactly this many batches per epoch (crucial for DDP)
    """
    # L3 Verification Gate: Load verified IDs if they exist in the cohort directory
    verified_ids = None
    if level == "L3" and tar_paths:
        try:
            # Assume verified_annotations.json is sibling to the TAR shard folder
            shard_dir = Path(tar_paths[0]).parent
            va_path   = shard_dir / "verified_annotations.json"
            if not va_path.exists():
               va_path = shard_dir.parent / "L3" / "verified_annotations.json"

            if va_path.exists():
                import json as _json
                va = _json.loads(va_path.read_bytes())
                verified_ids = {
                    a["image_id"] if isinstance(a["image_id"], str) else f"{a['image_id']:06d}"
                    for a in va["annotations"]
                    if a.get("m1m2_verified", False)
                }
        except Exception:
            pass

    # FINAL BRUTE-FORCE STABILIZATION: Set resampled=True universally by default.
    # The dataset MUST be infinite to prevent PyTorch from emptying the iterator and returning -1.0 metrics.
    # HOWEVER, we must allow overriding this for Validation to prevent infinite loops.
    rs = True if force_resampled is None else force_resampled

    dataset = (
        wds.WebDataset(tar_paths, resampled=rs, shardshuffle=True, empty_check=False)
        .compose(wds.split_by_worker)
        .shuffle(1000)
        .map(lambda s: _decode_sample(s, target_size, level, verified_ids=verified_ids, augmenter=augmenter))
    )

    # DATA PROVENANCE AUDIT
    print(f"\n[DATASET LOAD] Initializing Streaming Loader")
    print(f"[DATASET LOAD] Source Shards: {tar_paths[:3]} ... (+{len(tar_paths)-3} more)")
    print(f"[DATASET LOAD] Resampled (Infinite): {rs}\n")

    if rs:
        # Training (Infinite): Natively signal StopIteration after X steps
        if steps_per_epoch is not None:
            dataset = dataset.with_epoch(steps_per_epoch * batch_size)
    else:
        # Validation/Test (Finite): Uncap and override shard-count reporting.
        # This ensures Lightning reads the entire dataset until physical StopIteration.
        dataset = dataset.with_length(100000) 

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=pin_memory,
        drop_last=True if steps_per_epoch is None else False,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
    )

# ---------------------------------------------------------------------------
# Real-world validation dataset (COCO JSON annotations)
# ---------------------------------------------------------------------------

class RealValDataset(Dataset):
    def __init__(
        self,
        coco_json: Path,
        image_root: Path,
        target_size: tuple[int, int],
        augmenter: Optional[object] = None,
    ) -> None:
        self.target_size = target_size
        self.image_root  = image_root
        self.augmenter   = augmenter

        # DATA PROVENANCE AUDIT
        print(f"\n[DATASET LOAD] Initializing Real-World Test Set")
        print(f"[DATASET LOAD] Annotation Path: {coco_json}")
        print(f"[DATASET LOAD] Image Root Path: {image_root}\n")

        with open(coco_json) as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.ann_map = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("category_id") in _CLASS_IDS:
                self.ann_map[ann["image_id"]].append(ann)

        if not self.images:
            raise RuntimeError(f"No images found in {coco_json}")

        log.info(f"RealValDataset: {len(self.images)} images from {coco_json}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        info = self.images[idx]
        img_path = self.image_root / info["file_name"]
        
        if not img_path.exists():
            # Fallback for COCO json requesting jpg when disk has png
            alt_path = Path(str(img_path).replace('.jpg', '.png').replace('.JPG', '.png'))
            if alt_path.exists():
                img_path = alt_path

        try:
            img = Image.open(img_path).convert("RGB")
            orig_w, orig_h = img.size
            H, W = self.target_size
            img = img.resize((W, H), Image.BILINEAR)
        except (FileNotFoundError, Exception) as e:
            print(f"WARNING: Skipping missing or corrupted image: {img_path} ({e})")
            return self.__getitem__((idx + 1) % len(self.images))

        sx = W / orig_w
        sy = H / orig_h

        # L1 linear exposure
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = np.clip(img_np, 0.0, 1.0)
        img_t  = torch.from_numpy(img_np).permute(2, 0, 1)
        

        boxes, labels = [], []
        for ann in self.ann_map.get(info["id"], []):
            # ROOT-CAUSE FIX: Explicit XYXY Conversion
            # COCO format is [x, y, w, h]
            x, y, w, h = ann["bbox"]
            
            # 1. Convert to XYXY in original coordinate space
            x1, y1 = float(x), float(y)
            x2, y2 = float(x + w), float(y + h)
            
            # 2. Scale to target resolution
            x1, y1 = x1 * sx, y1 * sy
            x2, y2 = x2 * sx, y2 * sy
            
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
                
            boxes.append([x1, y1, x2, y2])
            
            # ROOT-CAUSE LABEL FIX: Real-world COCO JSONs are natively 1-indexed (1=Car).
            # Remove double-shift to ensure alignment with model expectations.
            label = ann["category_id"]
            labels.append(label)

        boxes_t  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long)

        if self.augmenter is not None:
            img_t, boxes_t = self.augmenter(img_t, boxes_t)

        # [STRICT HYGIENE] No ImageNet normalization in dataset.
        # Outputs raw [0, 1] FloatTensor. Model handles normalization internally.
        # img_t = TF.normalize(img_t, IMG_MEAN, IMG_STD)

        return {
            "image":    img_t.clone(),
            "boxes":    boxes_t.clone(),
            "labels":   labels_t.clone(),
            "image_id": info["id"],
            "file_name": info["file_name"],
        }


def _collate_real(batch: list[dict]) -> tuple[list[torch.Tensor], list[dict]]:
    images = [b["image"].clone() for b in batch]
    targets = []
    for b in batch:
        # ROOT-CAUSE RESET: Force clean memory allocation for pin_memory safety
        targets.append({
            "boxes": b["boxes"].clone(),
            "labels": b["labels"].clone(),
            "meta": {"image_id": b["image_id"], "file_name": b["file_name"]}
        })
    return images, targets
