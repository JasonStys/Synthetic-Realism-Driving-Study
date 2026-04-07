# -*- coding: utf-8 -*-
"""
btl_stage1_pilot.py  --  BTL++ Canary ROI Audit (10-Epoch Pilot)
=================================================================
Validates the Informational ROI of the BTL++ foundation before committing
to the 17.6-day full compute cycle.

Pipeline
--------
  1. Synthetic Foundation (--epochs epochs, --level L1|L3)
       Train YOLOv8 on the BTL COCO cohort with Mixup + AMP.
  2. FC Reinitialization  (The Bridge)
       Strip the synthetic classification head (cv3 for YOLOv8).
       Reinitialise with N(0, 0.01) -- identical to btl_bridge_surgery.py.
  3. Real-World Adaptation (--adapt_ratio fraction of KITTI, --epochs epochs)
       Fine-tune the bridged weights on native KITTI (image_2 / label_2).
  4. Real-Only Baseline
       Train YOLOv8 from scratch on the same KITTI subset, same epoch count.
  5. ROI Gate
       delta_mAP = mAP_BTL_adapted - mAP_real_only_baseline
       Gate: delta_mAP > +2.0 pp  ->  GO (full cycle justified)

NaN Shield
----------
  GradScaler overflow is tracked every step.  If loss becomes NaN/Inf,
  training is aborted and an emergency checkpoint is written.

Multi-GPU P2P Latency (A5500 only)
-----------------------------------
  When nproc_per_node=2, a 512MB all-reduce bandwidth probe is run
  after DDP init and logged in the pilot report.

Usage
-----
  # Smoke test (single GPU, 2 epochs)
  python phase1_model_training/train/btl_stage1_pilot.py \\
      --arch yolov8 --level L1 --epochs 2 --adapt_ratio 0.1 --smoke

  # Full Canary ROI Audit (dual A5500 -- HPC ONLY)
  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_pilot.py \\
      --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.1

  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_pilot.py \\
      --arch yolov8 --level L3 --epochs 10 --adapt_ratio 0.1

Outputs
-------
  phase1_model_training/outputs/pilot/
    {arch}_{level}_pilot_foundation.pt
    {arch}_{level}_pilot_bridged.pt
    {arch}_{level}_pilot_adapted.pt
    {arch}_{level}_pilot_baseline.pt
    {arch}_{level}_pilot_report.json      <-- ROI Gate verdict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WORKSPACE    = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = WORKSPACE / "phase1_model_training" / "configs" / "protocol.yaml"

KITTI_ROOT   = WORKSPACE / "Datasets" / "real" / "kitti" / "training"

# KITTI class → BTL category_id mapping
# Car, Van → 1 (car); Pedestrian, Person_sitting → 2 (ped); Truck → 3 (truck)
# DontCare, Cyclist, Tram, Misc → skip
KITTI_TO_BTL: dict[str, int] = {
    "Car":            1,
    "Van":            1,
    "Pedestrian":     2,
    "Person_sitting": 2,
    "Truck":          3,
}

REINIT_STD      = 0.01     # N(0, sigma) for FC head reinitialization
ROI_GATE_PP     = 2.0      # minimum delta_mAP50 (pp) to return GO
NAN_ABORT_STEPS = 3        # consecutive NaN loss steps before hard abort
P2P_PROBE_MB    = 512      # all-reduce probe tensor size in MB


# ---------------------------------------------------------------------------
# Protocol loader
# ---------------------------------------------------------------------------

def load_protocol() -> dict:
    import yaml
    with open(PROTOCOL_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def is_ddp() -> bool:
    return dist.is_available() and dist.is_initialized()

def is_main() -> bool:
    if not is_ddp():
        return True
    return dist.get_rank() == 0

def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))

def world_size() -> int:
    if is_ddp():
        return dist.get_world_size()
    return 1

def barrier():
    if is_ddp():
        dist.barrier()


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# P2P latency probe (dual-GPU only)
# ---------------------------------------------------------------------------

def p2p_latency_probe() -> Optional[dict]:
    """
    Runs a 512 MB all-reduce bandwidth test across all DDP ranks.
    Returns bandwidth dict on rank 0, None on workers.
    Only meaningful when world_size() >= 2.
    """
    if world_size() < 2:
        return {"note": "single-GPU -- P2P probe skipped", "bandwidth_GBps": None}

    device = torch.device(f"cuda:{local_rank()}")
    n_elems = (P2P_PROBE_MB * 1024 * 1024) // 4   # float32 elements
    probe   = torch.ones(n_elems, device=device)

    # Warm-up
    for _ in range(3):
        dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(device)

    # Timed
    t0 = time.perf_counter()
    N  = 10
    for _ in range(N):
        dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(device)
    elapsed_s  = (time.perf_counter() - t0) / N

    # Bandwidth: 2 * (n_elems * 4 bytes) / elapsed  (factor 2 for reduce + broadcast)
    bytes_transferred = 2 * n_elems * 4
    bandwidth_GBps    = bytes_transferred / elapsed_s / 1e9

    result = {
        "probe_MB":       P2P_PROBE_MB,
        "n_iterations":   N,
        "elapsed_s":      round(elapsed_s, 4),
        "bandwidth_GBps": round(bandwidth_GBps, 3),
    }
    # Protocol limit: expect >= 100 GB/s for NVLink A5500
    result["within_protocol"] = bandwidth_GBps >= 100.0
    if is_main():
        tag = "PASS" if result["within_protocol"] else "WARN"
        log.info(f"[P2P PROBE] {tag}  {bandwidth_GBps:.1f} GB/s  "
                 f"(protocol >= 100 GB/s for NVLink)")
    return result if is_main() else None


# ---------------------------------------------------------------------------
# NaN watchdog
# ---------------------------------------------------------------------------

class NaNWatchdog:
    def __init__(self, abort_steps: int = NAN_ABORT_STEPS):
        self.abort_steps   = abort_steps
        self.consecutive   = 0
        self.total_events  = 0
        self.overflow_count = 0     # GradScaler overflow events

    def check(self, loss: torch.Tensor, scaler: GradScaler) -> bool:
        """Returns True if training should abort."""
        is_nan = not torch.isfinite(loss)

        # Track GradScaler overflow (_found_inf_per_device is a dict in older
        # PyTorch and a method in newer versions — guard against both)
        _fid = getattr(scaler, "_found_inf_per_device", None)
        if isinstance(_fid, dict) and any(v.item() for v in _fid.values()):
            self.overflow_count += 1

        if is_nan:
            self.consecutive  += 1
            self.total_events += 1
            log.warning(f"[NaN WATCHDOG] loss={loss.item():.4e}  "
                        f"consecutive={self.consecutive}/{self.abort_steps}")
            if self.consecutive >= self.abort_steps:
                log.error("[NaN WATCHDOG] ABORT threshold reached.")
                return True
        else:
            self.consecutive = 0
        return False

    def summary(self) -> dict:
        return {
            "total_nan_events":   self.total_events,
            "overflow_events":    self.overflow_count,
            "shield_active":      True,   # always active in this pilot
            "abort_triggered":    self.consecutive >= self.abort_steps,
        }


# ---------------------------------------------------------------------------
# KITTI native dataset
# ---------------------------------------------------------------------------

class KITTIDataset(Dataset):
    """
    Reads native KITTI training split (image_2 / label_2).
    Returns (image_tensor, targets_dict) compatible with
    the detection head used in the foundation training.

    targets_dict keys: boxes [N,4] (x1y1x2y2, float32),
                       labels [N] (int64, BTL category IDs 1-3)
    """

    IMG_SIZE = (640, 640)   # resize to standard detection input

    def __init__(
        self,
        img_dir:  Path,
        lbl_dir:  Path,
        indices:  list[int],
        augment:  bool = False,
    ):
        img_paths = sorted(img_dir.glob("*.png"))
        self.samples  = [(img_paths[i], lbl_dir / img_paths[i].with_suffix(".txt").name)
                         for i in indices]
        self.augment  = augment
        self.transform = T.Compose([
            T.ToTensor(),
            T.Resize(self.IMG_SIZE, antialias=True),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image
        img_path, lbl_path = self.samples[idx]

        img    = Image.open(img_path).convert("RGB")
        w_orig = img.width
        h_orig = img.height
        img_t  = self.transform(img)

        # Scale factors for bbox normalization
        sx = self.IMG_SIZE[1] / w_orig
        sy = self.IMG_SIZE[0] / h_orig

        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) < 9:
                    continue
                cls_str = parts[0]
                btl_id  = KITTI_TO_BTL.get(cls_str)
                if btl_id is None:
                    continue    # DontCare, Cyclist, Tram, Misc
                x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                # Apply resize scaling
                x1 *= sx; x2 *= sx; y1 *= sy; y2 *= sy
                if x2 > x1 and y2 > y1:   # skip degenerate boxes
                    boxes.append([x1, y1, x2, y2])
                    labels.append(btl_id)

        targets = {
            "boxes":  torch.tensor(boxes,  dtype=torch.float32) if boxes
                      else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)   if labels
                      else torch.zeros((0,),  dtype=torch.int64),
        }
        return img_t, targets


def _kitti_collate(batch):
    images  = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


def make_kitti_loader(
    adapt_ratio: float,
    batch_size:  int,
    seed:        int,
    split:       str = "train",
    num_workers: int = 4,
) -> Optional[DataLoader]:
    """
    Returns a DataLoader over `adapt_ratio` fraction of KITTI training images.
    split='train' uses first (1-0.2)×adapt_ratio fraction;
    split='val'   uses last  0.2×adapt_ratio fraction (held out for mAP eval).
    """
    img_dir = KITTI_ROOT / "image_2"
    lbl_dir = KITTI_ROOT / "label_2"
    if not img_dir.exists():
        log.warning(f"KITTI image_2 not found at {img_dir}")
        return None

    all_imgs = sorted(img_dir.glob("*.png"))
    n_total  = len(all_imgs)
    n_subset = max(1, int(n_total * adapt_ratio))

    # Deterministic shuffle then split
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_total)[:n_subset].tolist()
    indices.sort()

    # 80/20 train/val split of the subset
    n_val   = max(1, int(n_subset * 0.2))
    n_train = n_subset - n_val
    if split == "train":
        chosen = indices[:n_train]
        augment = True
    else:
        chosen = indices[n_train:]
        augment = False

    if not chosen:
        return None

    dataset = KITTIDataset(img_dir, lbl_dir, chosen, augment=augment)
    sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset, shuffle=(split == "train"))
        if is_ddp() else None
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None and split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        collate_fn=_kitti_collate,
    )


# ---------------------------------------------------------------------------
# BTL synthetic dataset — direct phase0_final COCO + raw image loader
# ---------------------------------------------------------------------------

BTL_COHORT_ROOT = WORKSPACE / "Datasets" / "cache" / "btl" / "phase0_final"
BTL_VOLUME      = 7_539          # images per cohort — protocol constant
BTL_IMG_SIZE    = (640, 640)     # H × W resize target
BTL_CATEGORIES  = {1, 2, 3}     # car=1 / ped=2 / truck=3; silent-bus 4/47 excluded

_LEVEL_DIR: dict[str, str] = {
    "L1": "synscapes",
    "L2": "urbansyn",
    "L3": "realdrivesim",
}

_BTL_IMG_MEAN = [0.485, 0.456, 0.406]
_BTL_IMG_STD  = [0.229, 0.224, 0.225]


def _hwc_f32_np_to_chw_torch(img_np: np.ndarray) -> torch.Tensor:
    """H×W×C float32 ndarray → C×H×W tensor without ``torch.from_numpy``.

    With NumPy 2.x + older PyTorch wheels, ``torch.from_numpy`` can raise
    ``RuntimeError: Numpy is not available`` inside forked DataLoader workers.
    Copying via ``tobytes`` + ``torch.frombuffer`` avoids the NumPy C-API bridge.
    """
    img_c = np.ascontiguousarray(img_np, dtype=np.float32)
    # bytearray: writable buffer (torch warns on read-only bytes from tobytes)
    buf = bytearray(img_c.tobytes(order="C"))
    t_hwc = torch.frombuffer(buf, dtype=torch.float32, count=img_c.size).reshape(img_c.shape)
    return t_hwc.permute(2, 0, 1).clone()


def _btl_linear(img_np: np.ndarray) -> np.ndarray:
    """L1 physics: strict linear clamp — PBR renders already in linear light."""
    return np.clip(img_np, 0.0, 1.0)


def _btl_drago(img_np: np.ndarray, bias: float = 0.85) -> np.ndarray:
    """L2 physics: Drago 2003 logarithmic tonemapper (bias=0.85)."""
    img_np = img_np.astype(np.float32)
    L_max  = max(float(img_np.max()), 1e-6)
    L_w    = img_np / L_max
    log_b  = np.log(bias) / np.log(0.5)
    denom  = np.log10(L_max + 1)
    numer  = np.log(L_w + 1)
    adapt  = np.log(2.0 + 8.0 * (L_w ** log_b))
    L_d    = (L_max / max(denom, 1e-6)) * (numer / np.maximum(adapt, 1e-6))
    return np.clip(np.nan_to_num(L_d, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _btl_physics(img_np: np.ndarray, level: str) -> np.ndarray:
    if level == "L1":
        return _btl_linear(img_np)
    elif level == "L2":
        return _btl_drago(img_np)
    else:  # L3 — adverse weather, preserve raw appearance
        return _btl_linear(img_np)


class BTLDataset(Dataset):
    """
    Direct-image loader for phase0_final COCO cohorts.

    Reads train_coco.json (image paths + annotations) from
    Datasets/cache/btl/phase0_final/<cohort>/.  Images are loaded
    from their original WORKSPACE-relative paths recorded in file_name.

    L1 scale factor (SF=1.4509) is already baked into the COCO bboxes;
    runtime resize to 640×640 applies proportional bbox scaling automatically.

    L3 filter: only image_ids with ≥1 m1m2_verified=True annotation in
    verified_annotations.json are included (58.3% HDL-32E recovery index).

    NaN shield: pixel tensors are sanitised before leaving __getitem__ to
    prevent malformed values from reaching the AMP GradScaler.
    """

    def __init__(self, level: str, indices: list[int], augment: bool = False):
        from PIL import Image as _PILImage  # local import to avoid top-level dep at import time
        self._PIL = _PILImage

        cohort_dir = BTL_COHORT_ROOT / _LEVEL_DIR[level]
        self.level   = level
        self.augment = augment
        # img_root: parent of the "Datasets/" tree.
        # COCO file_name is stored as "Datasets/synthetic/..." so we need the
        # directory that contains "Datasets/".  BTL_COHORT_ROOT lives inside
        # Datasets/cache/btl/phase0_final so parents[3] is that directory.
        self._img_root = BTL_COHORT_ROOT.parents[3]

        # Load COCO
        coco     = json.loads((cohort_dir / "train_coco.json").read_bytes())
        img_map  = {img["id"]: img for img in coco["images"]}

        # L3: build verified image_id set (m1m2 gate, 58.3% recovery)
        verified_ids: Optional[set] = None
        if level == "L3":
            va_path = BTL_COHORT_ROOT / "L3" / "verified_annotations.json"
            if va_path.exists():
                va = json.loads(va_path.read_bytes())
                verified_ids = {
                    a["image_id"]
                    for a in va["annotations"]
                    if a.get("m1m2_verified", False)
                }

        # Sorted image pool, filtered for L3
        all_ids = sorted(img_map.keys())
        if verified_ids is not None:
            all_ids = [i for i in all_ids if i in verified_ids]

        # Apply index subset (train/val split applied externally)
        self.images = [img_map[all_ids[i]] for i in indices if i < len(all_ids)]

        # Build annotation lookup: image_id → list[ann]
        ann_by_img: dict[int, list] = {}
        for ann in coco["annotations"]:
            if ann.get("category_id") not in BTL_CATEGORIES:
                continue   # silent-bus / unknown class guard
            ann_by_img.setdefault(ann["image_id"], []).append(ann)
        self.ann_by_img = ann_by_img

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_meta = self.images[idx]
        img_path = self._img_root / img_meta["file_name"]

        img    = self._PIL.open(img_path).convert("RGB")
        w_orig, h_orig = img.size
        img_np = np.array(
            img.resize((BTL_IMG_SIZE[1], BTL_IMG_SIZE[0]), self._PIL.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        # Level-specific physics
        img_np = _btl_physics(img_np, self.level)

        # NaN shield — catch malformed pixels before AMP scaler
        if not np.isfinite(img_np).all():
            img_np = np.nan_to_num(img_np, nan=0.0, posinf=1.0, neginf=0.0)

        img_t = T.functional.normalize(
            _hwc_f32_np_to_chw_torch(img_np),
            mean=_BTL_IMG_MEAN, std=_BTL_IMG_STD,
        )

        # Scale bboxes to match 640×640 resize
        sx = BTL_IMG_SIZE[1] / w_orig
        sy = BTL_IMG_SIZE[0] / h_orig

        boxes, labels = [], []
        for ann in self.ann_by_img.get(img_meta["id"], []):
            cat = ann.get("category_id")
            if cat not in BTL_CATEGORIES:
                continue
            x, y, w, h = ann["bbox"]
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                boxes.append([x1, y1, x2, y2])
                labels.append(cat)

        targets = {
            "boxes":  torch.tensor(boxes,  dtype=torch.float32)
                      if boxes  else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)
                      if labels else torch.zeros((0,),   dtype=torch.int64),
        }
        return img_t, targets


def _btl_collate(batch):
    images  = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


def make_synthetic_loader(
    level:       str,
    batch_size:  int,
    seed:        int,
    split:       str = "train",
    num_workers: int = 4,
) -> Optional[DataLoader]:
    """
    Returns a DataLoader for the BTL phase0_final cohort.
    Deterministic 80/20 train/val split seeded by `seed`.
    Logs 'Loader: PASS' on successful init.
    """
    cohort_dir = BTL_COHORT_ROOT / _LEVEL_DIR[level]
    if not cohort_dir.exists():
        log.error(f"[BTL Loader] FAIL — cohort directory not found: {cohort_dir}")
        return None

    # Determine pool size (post-L3-filter mirrors BTLDataset logic)
    coco    = json.loads((cohort_dir / "train_coco.json").read_bytes())
    all_ids = sorted(set(img["id"] for img in coco["images"]))

    if level == "L3":
        va_path = BTL_COHORT_ROOT / "L3" / "verified_annotations.json"
        if va_path.exists():
            va = json.loads(va_path.read_bytes())
            verified = {
                a["image_id"]
                for a in va["annotations"]
                if a.get("m1m2_verified", False)
            }
            all_ids = [i for i in all_ids if i in verified]

    n_total = len(all_ids)
    rng     = np.random.default_rng(seed)
    perm    = rng.permutation(n_total).tolist()

    n_val   = max(1, int(n_total * 0.2))
    n_train = n_total - n_val
    if split == "train":
        indices = sorted(perm[:n_train])
        augment = True
    else:
        indices = sorted(perm[n_train:])
        augment = False

    dataset = BTLDataset(level=level, indices=indices, augment=augment)
    log.info(
        f"[BTL Loader] PASS  level={level}  split={split}  "
        f"n={len(dataset)}  pool={n_total}/{BTL_VOLUME}"
    )

    sampler = (
        torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=(split == "train")
        ) if is_ddp() else None
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None and split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        collate_fn=_btl_collate,
    )


# ---------------------------------------------------------------------------
# Model (YOLOv8 only for pilot)
# ---------------------------------------------------------------------------

def build_yolov8(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Load YOLOv8-small via the production models.py build_model."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from models import build_model
    return build_model(arch="yolov8", pretrained=pretrained)


# ---------------------------------------------------------------------------
# FC reinitialization (identical logic to btl_bridge_surgery.py)
# ---------------------------------------------------------------------------

def reinitialize_fc_head(model: nn.Module) -> int:
    """
    Reinitialise YOLOv8 Detect head cv3 classification convolutions
    with N(0, REINIT_STD).  Returns number of reinitialized parameter tensors.
    """
    n_reinit = 0
    target_module = None

    # YOLOv8: _UltralyticsWrapper.model is DetectionModel;
    #          DetectionModel.model is Sequential; last element is Detect head.
    try:
        inner = model.model if hasattr(model, "model") else model
        # DetectionModel wraps layers in its own .model (Sequential)
        seq = inner.model if hasattr(inner, "model") else inner
        detect = seq[-1]
        if hasattr(detect, "cv3"):
            target_module = detect.cv3
        elif hasattr(model, "detect"):
            target_module = model.detect.cv3
    except (AttributeError, IndexError, TypeError):
        pass

    if target_module is None:
        # Fallback: reinitialise any Linear / Conv named 'head' or 'cls'
        log.warning("[FC REINIT] Could not locate cv3; falling back to name-based scan.")
        for name, m in model.named_modules():
            if any(k in name.lower() for k in ("head", "cls", "detect")):
                if isinstance(m, (nn.Linear, nn.Conv2d)):
                    nn.init.normal_(m.weight, mean=0.0, std=REINIT_STD)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                    n_reinit += 1
        return n_reinit

    # Reinitialise the located module and all its children
    for m in target_module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(m.weight, mean=0.0, std=REINIT_STD)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            n_reinit += 1

    return n_reinit


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def _build_yolo_batch(images: torch.Tensor, targets: list[dict], device: torch.device) -> dict:
    """
    Convert (images [B,3,H,W], targets list[{boxes,labels}]) to the
    Ultralytics v8DetectionLoss batch dict:
      img       : [B, 3, H, W]
      batch_idx : [N_total]   — which image each box belongs to
      cls       : [N_total]   — 0-indexed class (our 1,2,3 → 0,1,2)
      bboxes    : [N_total,4] — normalised x_c, y_c, w, h
    """
    H, W = images.shape[2], images.shape[3]
    batch_idx_list, cls_list, bbox_list = [], [], []
    for i, tgt in enumerate(targets):
        boxes  = tgt["boxes"]   # [N_i, 4] xyxy absolute
        labels = tgt["labels"]  # [N_i] 1-indexed
        n = len(boxes)
        if n == 0:
            continue
        batch_idx_list.append(torch.full((n,), i, dtype=torch.float32))
        cls_list.append((labels.float() - 1.0))   # 1,2,3 → 0,1,2
        # xyxy → normalised xywh
        x_c = ((boxes[:, 0] + boxes[:, 2]) / 2) / W
        y_c = ((boxes[:, 1] + boxes[:, 3]) / 2) / H
        bw  = (boxes[:, 2] - boxes[:, 0]) / W
        bh  = (boxes[:, 3] - boxes[:, 1]) / H
        bbox_list.append(torch.stack([x_c, y_c, bw, bh], dim=1))

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list).to(device)
        cls       = torch.cat(cls_list).to(device)
        bboxes    = torch.cat(bbox_list).to(device)
    else:
        batch_idx = torch.zeros(0, device=device)
        cls       = torch.zeros(0, device=device)
        bboxes    = torch.zeros((0, 4), device=device)

    return {
        "img":       images.to(device, non_blocking=True),
        "batch_idx": batch_idx,
        "cls":       cls,
        "bboxes":    bboxes,
    }


def _compute_loss(model, images, targets, device):
    """
    Forward pass + loss for _UltralyticsWrapper (YOLOv8).
    Routes through Ultralytics v8DetectionLoss using the model.model.loss()
    interface which expects the YOLO batch dict format.
    Returns a scalar loss tensor.
    """
    batch  = _build_yolo_batch(images, targets, device)
    # model.model is the inner DetectionModel; its .loss() method
    # initialises the criterion on first call and returns (loss_sum, loss_items)
    inner  = model.module.model if hasattr(model, "module") else model.model
    result = inner.loss(batch)
    # result is (loss_scaled [scalar], loss_items [3]); we want the scalar
    if isinstance(result, (tuple, list)):
        return result[0].sum()
    return result.sum()


def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler:    GradScaler,
    device:    torch.device,
    watchdog:  NaNWatchdog,
    epoch:     int,
    cfg:       dict,
    tag:       str = "",
) -> dict:
    model.train()
    total_loss = 0.0
    n_steps    = 0
    grad_accum = cfg["training"]["grad_accum_steps"]

    optimizer.zero_grad(set_to_none=True)
    for step, (images, targets) in enumerate(loader):
        with autocast(enabled=cfg["training"]["amp"]):
            loss = _compute_loss(model, images, targets, device)
            loss = loss / grad_accum

        scaler.scale(loss).backward()

        # NaN shield check (unscaled loss)
        if watchdog.check(loss * grad_accum, scaler):
            log.error(f"[{tag}] Epoch {epoch+1}: NaN abort at step {step}")
            return {"loss": float("nan"), "nan_abort": True}

        if (step + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += (loss * grad_accum).item()
        n_steps    += 1

    return {"loss": total_loss / max(n_steps, 1), "nan_abort": False}


# ---------------------------------------------------------------------------
# Validation  (mAP50 proxy via IoU-matched TP/FP counting)
# ---------------------------------------------------------------------------

def _yolo_predict_boxes_batch(
    model: nn.Module, images: torch.Tensor, device: torch.device
) -> list[dict]:
    """
    Decode YOLOv8 detections for the pilot validator.

    Training feeds **ImageNet-normalized** tensors (values can exceed 1.0).
    ``YOLO.predict()`` treats any tensor with max>1 as 0–255 and divides by 255,
    which destroys those inputs and yields ~0 mAP.  We instead run the inner
    ``DetectionModel`` (same as training) and apply Ultralytics NMS; xyxy are in
    the same 640×640 space as KITTI targets.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return []
    from ultralytics.utils import nms as u_nms

    imgs = images.detach().float()
    if imgs.device != device:
        imgs = imgs.to(device)
    raw = inner(imgs)
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    # conf low so weak early checkpoints still contribute to the proxy metric
    det_batch = u_nms.non_max_suppression(
        raw,
        conf_thres=0.001,
        iou_thres=0.45,
        classes=None,
        agnostic=False,
        multi_label=True,
        max_det=300,
        nc=0,
    )
    preds: list[dict] = []
    for d in det_batch:
        if d is None or len(d) == 0:
            preds.append({
                "boxes":  torch.zeros(0, 4, device=device),
                "scores": torch.zeros(0, device=device),
            })
        else:
            preds.append({
                "boxes":  d[:, :4],
                "scores": d[:, 4],
            })
    return preds


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """
    Compute mAP50 proxy on the KITTI validation subset.
    Uses a simple TP/FP/FN count at IoU threshold 0.50.
    Full COCO-style mAP is computed by the production metrics.py;
    this proxy is sufficient for the ROI Gate delta comparison.
    """
    model.eval()
    tp = fp = fn = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        preds = _yolo_predict_boxes_batch(model, images, device)
        if getattr(model, "model", None) is None:
            raise RuntimeError(
                "btl_stage1_pilot.validate expects YOLOv8 (_UltralyticsWrapper with inner .model)."
            )
        B = len(targets)
        while len(preds) < B:
            preds.append({
                "boxes": torch.zeros(0, 4, device=device),
                "scores": torch.zeros(0, device=device),
            })
        preds = preds[:B]

        for pred, tgt in zip(preds, targets):
            gt_boxes  = tgt["boxes"].to(device)   # [G, 4] x1y1x2y2
            if isinstance(pred, dict):
                det_boxes = pred.get("boxes", torch.empty(0, 4))
                det_scores = pred.get("scores", torch.empty(0))
            elif isinstance(pred, (list, tuple)) and len(pred) >= 2:
                det_boxes, det_scores = pred[0], pred[1]
            else:
                det_boxes = det_scores = torch.empty(0)

            det_boxes = det_boxes.to(device) if isinstance(det_boxes, torch.Tensor) \
                        else torch.tensor(det_boxes, device=device)

            if len(gt_boxes) == 0 and len(det_boxes) == 0:
                continue
            if len(det_boxes) == 0:
                fn += len(gt_boxes)
                continue
            if len(gt_boxes) == 0:
                fp += len(det_boxes)
                continue

            # IoU matrix [D, G]
            iou = _box_iou(det_boxes, gt_boxes)
            matched_gt = set()
            for d in range(len(det_boxes)):
                best_g = int(iou[d].argmax())
                if iou[d, best_g] >= 0.50 and best_g not in matched_gt:
                    tp += 1
                    matched_gt.add(best_g)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-6)
    # Proxy mAP50 ~ F1 (single threshold) -- sufficient for delta comparison
    map50_proxy = f1

    return {
        "mAP50_proxy": round(map50_proxy * 100, 3),
        "precision":   round(precision * 100, 3),
        "recall":      round(recall * 100, 3),
        "F1":          round(f1 * 100, 3),
        "TP": tp, "FP": fp, "FN": fn,
    }


def _box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Vectorised IoU matrix [N, M]."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(0)
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter    = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union    = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_ckpt(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    digest = _sha256(path)
    path.with_suffix(".sha256").write_text(digest)
    return digest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="BTL++ Canary ROI Audit Pilot")
    ap.add_argument("--arch",         default="yolov8", choices=["yolov8"],
                    help="Architecture (pilot supports yolov8 only)")
    ap.add_argument("--level",        required=True, choices=["L1", "L3"],
                    help="Synthetic foundation cohort")
    ap.add_argument("--epochs",       type=int, default=10,
                    help="Foundation training epochs (also used for adaptation)")
    ap.add_argument("--adapt_ratio",  type=float, default=0.1,
                    help="Fraction of KITTI to use for adaptation (0.1 = 10%%)")
    ap.add_argument("--workspace",    default=".", type=str)
    ap.add_argument("--data_root",    default=None, type=str,
                    help="Override Datasets/ root (default: <workspace>/Datasets). "
                         "Use when data lives outside the repo, e.g. on HPC shared storage.")
    ap.add_argument("--no-wandb",     action="store_true")
    ap.add_argument("--smoke",        action="store_true",
                    help="Smoke test: 1 batch per epoch, no real validation")
    ap.add_argument("--seed",         type=int, default=42)
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    cfg       = load_protocol()

    # Override Datasets root if --data_root supplied (e.g. HPC shared storage)
    if args.data_root is not None:
        data_root = Path(args.data_root).resolve()
        global BTL_COHORT_ROOT, KITTI_ROOT
        BTL_COHORT_ROOT = data_root / "cache" / "btl" / "phase0_final"
        KITTI_ROOT      = data_root / "real" / "kitti" / "training"

    # -----------------------------------------------------------------------
    # DDP init
    # -----------------------------------------------------------------------
    use_ddp = "LOCAL_RANK" in os.environ and torch.cuda.device_count() > 1
    if use_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank())
    device = torch.device(f"cuda:{local_rank()}" if torch.cuda.is_available()
                          else "cpu")

    set_seed(args.seed + local_rank())

    out_dir = workspace / "phase1_model_training" / "outputs" / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_tag    = f"{args.arch}_{args.level}"
    batch_size = max(1, cfg["training"]["base_batch_size"] // max(world_size(), 1))
    n_workers  = 4 if not args.smoke else 0

    if is_main():
        log.info("=" * 64)
        log.info("  BTL++ Canary ROI Audit Pilot")
        log.info("=" * 64)
        log.info(f"  Architecture : {args.arch}")
        log.info(f"  Foundation   : {args.level}")
        log.info(f"  Epochs       : {args.epochs}")
        log.info(f"  KITTI ratio  : {args.adapt_ratio * 100:.0f}%")
        log.info(f"  World size   : {world_size()}")
        log.info(f"  Device       : {device}")
        log.info(f"  Smoke test   : {args.smoke}")
        log.info("=" * 64)

    # -----------------------------------------------------------------------
    # P2P latency probe
    # -----------------------------------------------------------------------
    barrier()
    p2p_result = p2p_latency_probe()

    # -----------------------------------------------------------------------
    # Phase A: Synthetic Foundation Training
    # -----------------------------------------------------------------------
    if is_main():
        log.info(f"\n--- Phase A: Synthetic Foundation ({args.level}, {args.epochs} epochs) ---")

    model_syn = build_yolov8(num_classes=cfg["data"]["num_classes"], pretrained=True)
    model_syn = model_syn.to(device)
    if use_ddp:
        model_syn = DDP(model_syn, device_ids=[local_rank()])

    syn_train_loader = make_synthetic_loader(
        args.level, batch_size=batch_size, seed=args.seed,
        split="train", num_workers=n_workers,
    )
    syn_val_loader = make_synthetic_loader(
        args.level, batch_size=batch_size, seed=args.seed,
        split="val", num_workers=n_workers,
    )

    opt_syn = torch.optim.SGD(
        model_syn.parameters(),
        lr=cfg["training"]["lr"],
        momentum=cfg["training"]["momentum"],
        nesterov=cfg["training"]["nesterov"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched_syn = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_syn, T_max=args.epochs
    )
    scaler_syn = GradScaler(enabled=cfg["training"]["amp"])
    watchdog_syn = NaNWatchdog()

    syn_history = []
    for epoch in range(args.epochs):
        if use_ddp and hasattr(syn_train_loader.sampler, "set_epoch"):
            syn_train_loader.sampler.set_epoch(epoch)

        ep_res = train_one_epoch(
            model_syn, syn_train_loader, opt_syn, scaler_syn,
            device, watchdog_syn, epoch, cfg, tag="SYN"
        )
        sched_syn.step()
        syn_history.append(ep_res)

        if is_main():
            log.info(f"  [SYN Epoch {epoch+1:02d}/{args.epochs}]  loss={ep_res['loss']:.4f}"
                     + ("  NaN abort!" if ep_res.get("nan_abort") else ""))
        if ep_res.get("nan_abort"):
            break

        if args.smoke:
            break   # one epoch is enough for smoke test

    # Save foundation checkpoint
    syn_ckpt_path = out_dir / f"{run_tag}_pilot_foundation.pt"
    if is_main():
        raw_model = model_syn.module if use_ddp else model_syn
        save_ckpt(syn_ckpt_path, {
            "arch": args.arch, "level": args.level,
            "epoch": args.epochs, "model_state": raw_model.state_dict(),
        })
        log.info(f"  Foundation checkpoint: {syn_ckpt_path.name}")

    barrier()

    # -----------------------------------------------------------------------
    # Phase B: FC Reinitialization (The Bridge)
    # -----------------------------------------------------------------------
    if is_main():
        log.info(f"\n--- Phase B: FC Reinitialization ---")

    raw_model = model_syn.module if use_ddp else model_syn
    n_reinit  = reinitialize_fc_head(raw_model)

    bridged_ckpt_path = out_dir / f"{run_tag}_pilot_bridged.pt"
    if is_main():
        save_ckpt(bridged_ckpt_path, {
            "arch": args.arch, "level": args.level,
            "model_state": raw_model.state_dict(),
            "reinit_params": n_reinit,
        })
        log.info(f"  Reinitialized {n_reinit} parameter tensors in FC head.")
        log.info(f"  Bridged checkpoint: {bridged_ckpt_path.name}")

    barrier()

    # -----------------------------------------------------------------------
    # Phase C: Real-World Adaptation (10% KITTI, adapt_ratio epochs)
    # -----------------------------------------------------------------------
    if is_main():
        log.info(f"\n--- Phase C: KITTI Adaptation ({args.adapt_ratio*100:.0f}%, "
                 f"{args.epochs} epochs) ---")

    kitti_train = make_kitti_loader(
        args.adapt_ratio, batch_size=batch_size, seed=args.seed,
        split="train", num_workers=n_workers
    )
    kitti_val = make_kitti_loader(
        args.adapt_ratio, batch_size=batch_size, seed=args.seed,
        split="val", num_workers=n_workers
    )

    if kitti_train is None:
        log.error("KITTI loader could not be initialised. Check Datasets/real/kitti/")
        return

    adapt_lr = cfg["training"]["lr"] * cfg["stage2"]["lr_factor"]
    opt_adapt = torch.optim.SGD(
        raw_model.parameters(),
        lr=adapt_lr,
        momentum=cfg["training"]["momentum"],
        nesterov=cfg["training"]["nesterov"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched_adapt = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_adapt, T_max=args.epochs
    )
    scaler_adapt = GradScaler(enabled=cfg["training"]["amp"])
    watchdog_adapt = NaNWatchdog()

    # Wrap adapted model in DDP if needed
    if use_ddp:
        model_adapted = DDP(raw_model, device_ids=[local_rank()])
    else:
        model_adapted = raw_model

    adapt_history = []
    for epoch in range(args.epochs):
        if use_ddp and hasattr(kitti_train.sampler, "set_epoch"):
            kitti_train.sampler.set_epoch(epoch)

        ep_res = train_one_epoch(
            model_adapted, kitti_train, opt_adapt, scaler_adapt,
            device, watchdog_adapt, epoch, cfg, tag="ADAPT"
        )
        sched_adapt.step()
        adapt_history.append(ep_res)

        if is_main():
            log.info(f"  [ADAPT Epoch {epoch+1:02d}/{args.epochs}]  loss={ep_res['loss']:.4f}")
        if ep_res.get("nan_abort"):
            break
        if args.smoke:
            break

    # Validate adapted model
    adapted_metrics = {}
    if kitti_val and not args.smoke:
        adapted_metrics = validate(
            model_adapted.module if use_ddp else model_adapted,
            kitti_val, device
        )
        if is_main():
            log.info(f"  [ADAPTED] mAP50_proxy={adapted_metrics['mAP50_proxy']}%  "
                     f"P={adapted_metrics['precision']}%  R={adapted_metrics['recall']}%")

    adapted_ckpt_path = out_dir / f"{run_tag}_pilot_adapted.pt"
    if is_main():
        save_ckpt(adapted_ckpt_path, {
            "arch": args.arch, "level": args.level,
            "model_state": (model_adapted.module if use_ddp else model_adapted).state_dict(),
            "metrics": adapted_metrics,
        })

    barrier()

    # -----------------------------------------------------------------------
    # Phase D: Real-Only Baseline (same 10% KITTI, from ImageNet init)
    # -----------------------------------------------------------------------
    if is_main():
        log.info(f"\n--- Phase D: Real-Only Baseline (10% KITTI, {args.epochs} epochs) ---")

    model_base = build_yolov8(num_classes=cfg["data"]["num_classes"], pretrained=True)
    model_base = model_base.to(device)
    if use_ddp:
        model_base = DDP(model_base, device_ids=[local_rank()])

    # Re-create KITTI loaders with a different seed to avoid data leakage
    kitti_train_base = make_kitti_loader(
        args.adapt_ratio, batch_size=batch_size, seed=args.seed + 99,
        split="train", num_workers=n_workers
    )
    kitti_val_base = make_kitti_loader(
        args.adapt_ratio, batch_size=batch_size, seed=args.seed + 99,
        split="val", num_workers=n_workers
    )

    opt_base    = torch.optim.SGD(
        model_base.parameters(), lr=adapt_lr,
        momentum=cfg["training"]["momentum"], nesterov=cfg["training"]["nesterov"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched_base   = torch.optim.lr_scheduler.CosineAnnealingLR(opt_base, T_max=args.epochs)
    scaler_base  = GradScaler(enabled=cfg["training"]["amp"])
    watchdog_base = NaNWatchdog()

    base_history = []
    for epoch in range(args.epochs):
        if kitti_train_base is None:
            break
        if use_ddp and hasattr(kitti_train_base.sampler, "set_epoch"):
            kitti_train_base.sampler.set_epoch(epoch)

        ep_res = train_one_epoch(
            model_base, kitti_train_base, opt_base, scaler_base,
            device, watchdog_base, epoch, cfg, tag="BASE"
        )
        sched_base.step()
        base_history.append(ep_res)
        if is_main():
            log.info(f"  [BASE Epoch {epoch+1:02d}/{args.epochs}]  loss={ep_res['loss']:.4f}")
        if ep_res.get("nan_abort"):
            break
        if args.smoke:
            break

    baseline_metrics = {}
    if kitti_val_base and not args.smoke:
        baseline_metrics = validate(
            model_base.module if use_ddp else model_base,
            kitti_val_base, device
        )
        if is_main():
            log.info(f"  [BASELINE] mAP50_proxy={baseline_metrics['mAP50_proxy']}%  "
                     f"P={baseline_metrics['precision']}%  R={baseline_metrics['recall']}%")

    baseline_ckpt_path = out_dir / f"{run_tag}_pilot_baseline.pt"
    if is_main():
        save_ckpt(baseline_ckpt_path, {
            "arch": args.arch, "level": args.level,
            "model_state": (model_base.module if use_ddp else model_base).state_dict(),
            "metrics": baseline_metrics,
        })

    barrier()

    # -----------------------------------------------------------------------
    # Phase E: ROI Gate
    # -----------------------------------------------------------------------
    if is_main():
        log.info(f"\n{'=' * 64}")
        log.info("  CANARY ROI AUDIT -- VERDICT")
        log.info(f"{'=' * 64}")

        map_adapted  = adapted_metrics.get("mAP50_proxy", 0.0)
        map_baseline = baseline_metrics.get("mAP50_proxy", 0.0)
        delta_pp     = map_adapted - map_baseline

        if args.smoke:
            verdict = "SMOKE_TEST"
            log.info("  [SMOKE] No mAP evaluation in smoke mode -- verdict deferred.")
        elif map_adapted == 0.0 and map_baseline == 0.0:
            verdict = "INCONCLUSIVE"
            log.warning("  [WARN] Both mAP values are 0 -- model output format may not be "
                        "compatible with the pilot validator. Inspect model wrapper.")
        elif delta_pp >= ROI_GATE_PP:
            verdict = "GO"
            log.info(f"  [GO]  delta_mAP = +{delta_pp:.2f}pp  >=  +{ROI_GATE_PP:.1f}pp gate")
            log.info(f"        BTL foundation justified. Full 17.6-day cycle authorised.")
        else:
            verdict = "NO-GO"
            log.warning(f"  [NO-GO]  delta_mAP = {delta_pp:+.2f}pp  <  +{ROI_GATE_PP:.1f}pp gate")
            log.warning(f"           BTL gain insufficient at pilot scale. "
                        f"Review foundation cohort / hyperparameters before full launch.")

        report = {
            "run_tag":           run_tag,
            "arch":              args.arch,
            "level":             args.level,
            "epochs":            args.epochs,
            "adapt_ratio":       args.adapt_ratio,
            "kitti_n_total":     len(sorted((KITTI_ROOT / "image_2").glob("*.png"))),
            "kitti_n_pilot":     max(1, int(len(sorted(
                (KITTI_ROOT/"image_2").glob("*.png"))) * args.adapt_ratio)),
            "adapted_metrics":   adapted_metrics,
            "baseline_metrics":  baseline_metrics,
            "delta_mAP50_pp":    round(delta_pp, 3),
            "roi_gate_threshold_pp": ROI_GATE_PP,
            "verdict":           verdict,
            "p2p_probe":         p2p_result,
            "nan_shield": {
                "foundation": watchdog_syn.summary(),
                "adaptation": watchdog_adapt.summary(),
                "baseline":   watchdog_base.summary(),
            },
            "smoke_test": args.smoke,
        }

        report_path = out_dir / f"{run_tag}_pilot_report.json"
        report_path.write_text(json.dumps(report, indent=2))

        log.info(f"\n  BTL adapted  mAP50: {map_adapted:.2f}%")
        log.info(f"  Real-only baseline : {map_baseline:.2f}%")
        log.info(f"  Delta              : {delta_pp:+.2f}pp")
        log.info(f"  NaN shield (syn)   : {watchdog_syn.total_events} events, "
                 f"overflow={watchdog_syn.overflow_count}")
        log.info(f"  NaN shield (adapt) : {watchdog_adapt.total_events} events, "
                 f"overflow={watchdog_adapt.overflow_count}")
        log.info(f"  VERDICT            : {verdict}")
        log.info(f"\n  Report: {report_path}")

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
