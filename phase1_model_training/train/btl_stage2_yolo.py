# -*- coding: utf-8 -*-
"""
btl_stage2_yolo.py — BTL++ Stage 2: Incremental Real-World Adaptation (YOLO)

Loads a bridged Stage 1 YOLO checkpoint (output of btl_bridge_surgery.py),
then fine-tunes it incrementally on increasing percentages of real-world
labeled images (Cityscapes or KITTI) to measure the Efficiency Bridge:
the data percentage where marginal mAP gain falls below 1% per 10% increment.

Protocol
--------
  Input  : {arch}_{level}_bridged_init.pt  from releases/v1.0.3/weights/
  Data   : Datasets/real/{dataset}/train_coco.json  (COCO format, BTL 3-class)
  Val    : Datasets/real/{dataset}/val_coco.json
  Loop   : increments [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]%
  Epochs : 10 per increment (hard-locked)
  LR     : Stage 1 LR × 0.1 = 0.001  (AdamW, preserves synthetic priors)
  Loss   : Ultralytics v8DetectionLoss (same path as btl_stage1_yolov8.py)
  Output : {arch}_{level}_{dataset}_adapted_{pct:03d}pct.pt at each increment
           {arch}_{level}_{dataset}_adapted_final.pt at completion
  Tags   : BTL_RUN_TAG=v2.0.0 for versioned output directories
  MLflow : experiment btl_phase1_foundation_stage2

Usage
-----
  # Single GPU (test / login node)
  python phase1_model_training/train/btl_stage2_yolo.py \\
      --arch yolov8 --level L2 --dataset cityscapes --workspace .

  # Dual GPU (Slurm A5500 production)
  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage2_yolo.py \\
      --arch yolov8 --level L2 --dataset cityscapes --workspace .

  --resume : restart from the last completed increment checkpoint
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.transforms.functional as TF
import yaml
from PIL import Image as PILImage
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent))
from metrics import BTLMetrics
from models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Stage 2 Protocol constants ────────────────────────────────────────────────
S2_INCREMENTS      = list(range(0, 101, 10))   # [0, 10, 20, ..., 100]
S2_EPOCHS_PER_INC  = 10                         # hard-locked
S2_LR              = 1e-3                        # Stage 1 LR (0.01) × 0.1
S2_WEIGHT_DECAY    = 5e-4
S2_GRAD_ACCUM      = 4
S2_GRAD_CLIP       = 10.0
S2_AMP             = True
S2_BASE_BATCH      = 8
S2_NUM_WORKERS     = 4
S2_MLFLOW_EXP      = "btl_phase1_foundation_stage2"
S2_EFFICIENCY_THOLD = 0.01   # < 1% mAP gain per 10% increment = bridge found
S2_PEDESTRIAN_PIVOT = 0.60

# Image normalisation (ImageNet)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

# BTL taxonomy category_id → class_idx
_CLASS_IDS = {1: 0, 2: 1, 3: 2}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_main() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_ckpt(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    digest = _sha256(path)
    path.with_suffix(".sha256").write_text(digest)
    log.info(f"  saved -> {path.name}  sha256={digest[:12]}...")
    return digest


# ─────────────────────────────────────────────────────────────────────────────
# Real-world COCO dataset (reuses RealValDataset pattern from btl_stage1_real_val)
# ─────────────────────────────────────────────────────────────────────────────

class RealCOCODataset(Dataset):
    """
    COCO-format real-world dataset loader (train or val split).
    Handles Cityscapes and KITTI via their respective val_coco.json /
    train_coco.json and flat images/ or images_train/ symlink directories.
    """

    def __init__(
        self,
        coco_json:   Path,
        image_root:  Path,
        target_size: tuple[int, int],   # (H, W)
    ) -> None:
        self.target_size = target_size
        self.image_root  = image_root

        with open(coco_json) as fh:
            coco = json.load(fh)

        self.images: list[dict] = coco["images"]
        self.ann_map: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("category_id") in _CLASS_IDS:
                self.ann_map[ann["image_id"]].append(ann)

        if not self.images:
            raise RuntimeError(f"No images in {coco_json}")

        log.info(
            f"RealCOCODataset: {len(self.images)} images, "
            f"{sum(len(v) for v in self.ann_map.values())} annotations from {coco_json.name}"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        info   = self.images[idx]
        img_pt = self.image_root / info["file_name"]

        img = PILImage.open(img_pt).convert("RGB")
        orig_w, orig_h = img.size
        H, W = self.target_size
        img = img.resize((W, H), PILImage.BILINEAR)
        sx, sy = W / orig_w, H / orig_h

        img_np = np.array(img, dtype=np.float32) / 255.0
        img_t  = TF.normalize(
            torch.from_numpy(img_np).permute(2, 0, 1),
            IMG_MEAN, IMG_STD,
        )

        boxes, labels = [], []
        for ann in self.ann_map.get(info["id"], []):
            x, y, w, h = ann["bbox"]
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(_CLASS_IDS[ann["category_id"]])

        boxes_t  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
        labels_t = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long)

        return {"image": img_t, "boxes": boxes_t, "labels": labels_t, "image_id": info["id"]}


def _collate_real(batch: list[dict]) -> dict:
    return {
        "images": torch.stack([b["image"]  for b in batch]),
        "boxes":  [b["boxes"]  for b in batch],
        "labels": [b["labels"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
    }


def _make_subset_loader(
    dataset:    RealCOCODataset,
    pct:        int,
    batch_size: int,
    seed:       int,
    world_size: int = 1,
    rank:       int = 0,
) -> Optional[DataLoader]:
    """
    Build a DataLoader over the first pct% of the dataset.
    Returns None for pct==0 (no real data increment).
    """
    if pct == 0:
        return None
    n = max(1, int(len(dataset) * pct / 100))
    indices = list(range(n))   # deterministic: same images at every run
    subset = Subset(dataset, indices)

    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(subset, num_replicas=world_size, rank=rank, shuffle=True)
        return DataLoader(
            subset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=S2_NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
            collate_fn=_collate_real,
            persistent_workers=S2_NUM_WORKERS > 0,
        )
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=S2_NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        collate_fn=_collate_real,
        persistent_workers=S2_NUM_WORKERS > 0,
    )


def _make_val_loader(
    dataset:    RealCOCODataset,
    batch_size: int,
    world_size: int = 1,
    rank:       int = 0,
) -> DataLoader:
    """
    Validation loader. Under DDP, every rank must iterate the model on val data
    (sharded via DistributedSampler); rank-0-only validation deadlocks NCCL.
    """
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=False,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=S2_NUM_WORKERS,
            pin_memory=True,
            drop_last=False,
            collate_fn=_collate_real,
            persistent_workers=S2_NUM_WORKERS > 0,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=S2_NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        collate_fn=_collate_real,
        persistent_workers=S2_NUM_WORKERS > 0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# YOLO-specific loss (reused from btl_stage1_yolov8.py)
# ─────────────────────────────────────────────────────────────────────────────

def _build_yolo_loss_batch(
    images:  torch.Tensor,
    targets: list[dict],
    device:  torch.device,
) -> dict:
    H, W = images.shape[2], images.shape[3]
    bi, cls, bboxes = [], [], []
    for i, tgt in enumerate(targets):
        boxes = tgt["boxes"]
        labels = tgt["labels"]
        n = int(boxes.shape[0])
        if n == 0:
            continue
        bi.append(torch.full((n,), float(i), dtype=torch.float32))
        cls.append(labels.float())
        xc = ((boxes[:, 0] + boxes[:, 2]) / 2) / W
        yc = ((boxes[:, 1] + boxes[:, 3]) / 2) / H
        bw = (boxes[:, 2] - boxes[:, 0]) / W
        bh = (boxes[:, 3] - boxes[:, 1]) / H
        bboxes.append(torch.stack([xc, yc, bw, bh], dim=1))

    if bi:
        return {
            "img":       images.to(device, non_blocking=True),
            "batch_idx": torch.cat(bi).to(device),
            "cls":       torch.cat(cls).to(device),
            "bboxes":    torch.cat(bboxes).to(device),
        }
    return {
        "img":       images.to(device, non_blocking=True),
        "batch_idx": torch.zeros(0, device=device),
        "cls":       torch.zeros(0, device=device),
        "bboxes":    torch.zeros((0, 4), device=device),
    }


def _compute_yolo_loss(
    model:   nn.Module,
    images:  torch.Tensor,
    targets: list[dict],
    device:  torch.device,
) -> torch.Tensor:
    batch = _build_yolo_loss_batch(images, targets, device)
    wrapper = model.module if hasattr(model, "module") else model
    inner   = wrapper.model
    result  = inner.loss(batch)
    if isinstance(result, (tuple, list)):
        return result[0].sum()
    return result.sum()


def _yolo_nms_preds(
    model:  nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> list[dict]:
    """NMS-based inference for validation (mirrors btl_stage1_real_val._yolo_val_preds_nms)."""
    from ultralytics.utils import nms as u_nms

    wrapper = model.module if hasattr(model, "module") else model
    inner   = getattr(wrapper, "model", None)
    if inner is None:
        return []

    imgs = images.detach().float()
    raw  = inner(imgs)
    if isinstance(raw, (list, tuple)):
        raw = raw[0]

    det_batch = u_nms.non_max_suppression(
        raw, conf_thres=0.001, iou_thres=0.45,
        classes=None, agnostic=False, multi_label=True, max_det=300, nc=0,
    )

    preds: list[dict] = []
    B = images.shape[0]
    for d in det_batch:
        if d is None or len(d) == 0:
            preds.append({"boxes": torch.zeros(0, 4, device=device),
                          "scores": torch.zeros(0, device=device),
                          "labels": torch.zeros(0, dtype=torch.long, device=device)})
        else:
            lab = d[:, 5].long().clamp(0) if d.shape[1] > 5 else torch.zeros(len(d), dtype=torch.long, device=device)
            preds.append({"boxes": d[:, :4].to(device), "scores": d[:, 4].to(device), "labels": lab.to(device)})
    while len(preds) < B:
        preds.append({"boxes": torch.zeros(0, 4, device=device),
                      "scores": torch.zeros(0, device=device),
                      "labels": torch.zeros(0, dtype=torch.long, device=device)})
    return preds[:B]


# ─────────────────────────────────────────────────────────────────────────────
# Training + validation passes
# ─────────────────────────────────────────────────────────────────────────────

def _adapt_step(
    model:     nn.Module,
    batch:     dict,
    optimizer: torch.optim.Optimizer,
    scaler:    GradScaler,
    step:      int,
    device:    torch.device,
) -> float:
    images  = batch["images"].to(device, non_blocking=True)
    boxes   = [b.to(device) for b in batch["boxes"]]
    labels  = [l.to(device) for l in batch["labels"]]
    targets = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

    with autocast(enabled=S2_AMP):
        loss = _compute_yolo_loss(model, images, targets, device) / S2_GRAD_ACCUM

    scaler.scale(loss).backward()

    if (step + 1) % S2_GRAD_ACCUM == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=S2_GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return float(loss.detach()) * S2_GRAD_ACCUM


def _validate(
    model:      nn.Module,
    loader:     DataLoader,
    device:     torch.device,
    world_size: int = 1,
    rank:       int = 0,
) -> dict[str, float]:
    """
    Evaluate model on the validation set.

    DDP-safe: each rank runs inference on its shard, then
    dist.all_gather_object collects every (pred, target) pair to rank 0.
    Rank 0 computes BTLMetrics on the full gathered set on CUDA with
    sync_on_compute=False (manual gather already merged all shards; CPU metrics
    under NCCL would raise "No backend type associated with device type cpu").
    Result dict is broadcast to all ranks so live logs match forensic eval.
    """
    model.eval()
    local_preds: list[dict] = []
    local_tgts:  list[dict] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            boxes  = [b.to(device) for b in batch["boxes"]]
            labels = [l.to(device) for l in batch["labels"]]
            with autocast(enabled=S2_AMP):
                preds = _yolo_nms_preds(model, images, device)
            for p, b, l in zip(preds, boxes, labels):
                local_preds.append({k: v.cpu() for k, v in p.items()})
                local_tgts.append({"boxes": b.cpu(), "labels": l.cpu()})

    if world_size > 1:
        # Gather all per-image predictions and targets from every rank to rank 0.
        all_preds_gathered = [None] * world_size
        all_tgts_gathered  = [None] * world_size
        dist.all_gather_object(all_preds_gathered, local_preds)
        dist.all_gather_object(all_tgts_gathered,  local_tgts)

        if rank == 0:
            merged_preds = [p for shard in all_preds_gathered for p in shard]
            merged_tgts  = [t for shard in all_tgts_gathered  for t in shard]
        else:
            merged_preds, merged_tgts = [], []
    else:
        merged_preds, merged_tgts = local_preds, local_tgts

    if rank == 0:
        # Under DDP, torchmetrics must not sync via NCCL on CPU tensors.
        sync_metrics = world_size <= 1
        btl = BTLMetrics(device, sync_on_compute=sync_metrics)
        if merged_preds:
            if device.type == "cuda":
                preds_in = [{k: v.to(device, non_blocking=True) for k, v in p.items()} for p in merged_preds]
                tgts_in = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in merged_tgts]
            else:
                preds_in, tgts_in = merged_preds, merged_tgts
            btl.update(preds_in, tgts_in)
        result = btl.compute()
    else:
        result = {}

    # Broadcast scalar result to all ranks so every rank has valid metrics.
    if world_size > 1:
        result_holder = [result]
        dist.broadcast_object_list(result_holder, src=0)
        result = result_holder[0]

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Efficiency Bridge tracker
# ─────────────────────────────────────────────────────────────────────────────

class EfficiencyBridgeTracker:
    def __init__(self, gain_threshold: float = S2_EFFICIENCY_THOLD):
        self.history: list[tuple[int, float]] = []
        self.gain_threshold = gain_threshold
        self.bridge_pct: Optional[int] = None

    def update(self, pct: int, map_val: float) -> None:
        self.history.append((pct, map_val))
        # Skip pathological 0→10% gain (FC reinit ⇒ mAP@0% ≈ 0). Align with forensic:
        # first eligible comparison is 10%→20% (requires ≥3 history entries).
        if len(self.history) < 3:
            return
        _, prev = self.history[-2]
        gain = map_val - prev
        if gain < self.gain_threshold and self.bridge_pct is None:
            self.bridge_pct = self.history[-2][0]
            log.info(
                f"  [EFFICIENCY BRIDGE] Detected at {self.bridge_pct}% real data "
                f"(marginal gain {gain:.4f} < threshold {self.gain_threshold:.4f})"
            )

    def summary(self) -> dict:
        return {
            "efficiency_bridge_pct": self.bridge_pct,
            "increment_history":     self.history,
            "gain_threshold":        self.gain_threshold,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Resume helper
# ─────────────────────────────────────────────────────────────────────────────

def _find_last_increment(weight_dir: Path, arch: str, level: str, dataset: str) -> int:
    import re
    pat = re.compile(
        rf"{re.escape(arch)}_{re.escape(level)}_{re.escape(dataset)}_adapted_(\d{{3}})pct\.pt"
    )
    completed = [int(m.group(1)) for f in weight_dir.glob(f"{arch}_{level}_{dataset}_adapted_*pct.pt")
                 if (m := pat.match(f.name))]
    return max(completed) if completed else -1


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="BTL Stage 2 YOLO Incremental Adaptation")
    ap.add_argument("--arch",    required=True, choices=["yolov8", "yolov10"])
    ap.add_argument("--level",   required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--dataset", required=True, choices=["cityscapes", "kitti"],
                    help="Real-world training dataset")
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--resume",  action="store_true",
                    help="Auto-detect last completed increment and resume")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-wandb",  action="store_true")
    ap.add_argument("--release-weights-dir", default=None,
                    help="Override path to bridged_init.pt directory (default: releases/v1.0.3/weights)")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    with open(workspace / "phase1_model_training" / "configs" / "protocol.yaml") as f:
        cfg = yaml.safe_load(f)

    # DDP init
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK",        0))
    world_size = int(os.environ.get("WORLD_SIZE",   1))
    if world_size > 1:
        dist.init_process_group(backend=cfg["hardware"]["backend"])
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    set_seed(cfg["experiment"]["seed"] + rank)

    run_tag    = os.environ.get("BTL_RUN_TAG", "v2.0.0")
    run_name   = f"{args.arch}_{args.level}_{args.dataset}_stage2"
    H, W       = cfg["data"]["image_size"]   # 768, 1024
    batch_size = cfg["training"]["base_batch_size"]

    # ── Paths ────────────────────────────────────────────────────────────────
    if args.release_weights_dir:
        release_dir = Path(args.release_weights_dir).resolve()
    else:
        release_dir = workspace / "phase1_model_training" / "outputs" / "releases" / "v1.0.3" / "weights"

    bridged_path = release_dir / f"{args.arch}_{args.level}_bridged_init.pt"
    if not bridged_path.is_file():
        log.error(f"Bridged checkpoint not found: {bridged_path}")
        log.error("Run: python phase1_model_training/train/btl_bridge_surgery.py "
                  f"--arch {args.arch} --level {args.level} --workspace .")
        return

    weight_dir = workspace / "phase1_model_training" / "outputs" / "weights" / run_tag
    weight_dir.mkdir(parents=True, exist_ok=True)

    real_root  = workspace / "Datasets" / "real" / args.dataset
    train_json = real_root / "train_coco.json"
    val_json   = real_root / "val_coco.json"

    # Image roots depend on which prepare_* was run
    train_img_root = real_root / "images_train"
    val_img_root   = real_root / "images"
    if not train_img_root.is_dir():
        train_img_root = real_root / "images"    # fallback

    for p, label in [(train_json, "train_coco.json"), (val_json, "val_coco.json"),
                     (train_img_root, "images dir")]:
        if not p.exists():
            log.error(f"Missing {label}: {p}")
            log.error("Run prepare_real_val_coco.py --split both first.")
            return

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_ds = RealCOCODataset(train_json, train_img_root, (H, W))
    val_ds   = RealCOCODataset(val_json,   val_img_root,   (H, W))
    val_loader = _make_val_loader(val_ds, batch_size, world_size, rank)

    # ── Resume ───────────────────────────────────────────────────────────────
    resume_from_pct = -1
    if args.resume:
        resume_from_pct = _find_last_increment(weight_dir, args.arch, args.level, args.dataset)
        if is_main():
            if resume_from_pct >= 0:
                log.info(f"RESUME: last completed increment = {resume_from_pct}%")
            else:
                log.info("RESUME: no prior increments found — starting fresh")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(args.arch, pretrained=False).to(device)

    if args.resume and resume_from_pct >= 0:
        resume_ckpt_path = weight_dir / (
            f"{args.arch}_{args.level}_{args.dataset}_adapted_{resume_from_pct:03d}pct.pt"
        )
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        if is_main():
            log.info(f"Loaded resumed model from {resume_ckpt_path.name}")
    else:
        ckpt = torch.load(bridged_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        if is_main():
            log.info(f"Loaded bridged checkpoint: {bridged_path.name}")

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=S2_LR, weight_decay=S2_WEIGHT_DECAY)
    scaler    = GradScaler(enabled=S2_AMP)

    if args.resume and resume_from_pct >= 0:
        ckpt2 = torch.load(
            weight_dir / f"{args.arch}_{args.level}_{args.dataset}_adapted_{resume_from_pct:03d}pct.pt",
            map_location="cpu", weights_only=False,
        )
        if "optimizer" in ckpt2:
            try:
                optimizer.load_state_dict(ckpt2["optimizer"])
            except Exception as e:
                log.warning(f"Could not restore optimizer: {e}")
        if "scaler" in ckpt2:
            try:
                scaler.load_state_dict(ckpt2["scaler"])
            except Exception as e:
                log.warning(f"Could not restore scaler: {e}")

    # ── Observability ─────────────────────────────────────────────────────────
    mlflow_run = None
    writer     = None
    if is_main() and not args.no_mlflow:
        try:
            import mlflow
            mlflow_dir = workspace / "mlflow"
            mlflow_dir.mkdir(exist_ok=True)
            mlflow.set_tracking_uri(f"file://{mlflow_dir}")
            mlflow.set_experiment(S2_MLFLOW_EXP)
            run_id_path = mlflow_dir / f"{run_name}.run_id"
            existing_rid = run_id_path.read_text().strip() if run_id_path.is_file() else None
            mlflow.start_run(run_name=run_name, run_id=existing_rid)
            run_id_path.write_text(mlflow.active_run().info.run_id)
            if not (args.resume and resume_from_pct >= 0):
                mlflow.log_params({
                    "arch": args.arch, "level": args.level, "dataset": args.dataset,
                    "lr": S2_LR, "epochs_per_increment": S2_EPOCHS_PER_INC,
                    "increments": str(S2_INCREMENTS), "run_tag": run_tag,
                    "bridged_from": bridged_path.name,
                })
            mlflow_run = mlflow
            log.info(f"MLflow run: {run_name}")
        except Exception as e:
            log.warning(f"MLflow init failed: {e}")

        writer_dir = workspace / "phase1_model_training" / "outputs" / "runs" / run_name
        writer_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(writer_dir)

    bridge_tracker = EfficiencyBridgeTracker()

    if is_main():
        log.info("=" * 64)
        log.info(f"BTL Stage 2 YOLO  |  {run_name}  |  device={device}")
        log.info(f"Bridged from      : {bridged_path.name}")
        log.info(f"Train images      : {len(train_ds)}  Val images: {len(val_ds)}")
        log.info(f"Increments        : {S2_INCREMENTS}")
        log.info(f"Epochs/increment  : {S2_EPOCHS_PER_INC}  LR={S2_LR}")
        log.info("=" * 64)

    # ── Incremental loop ──────────────────────────────────────────────────────
    global_step = 0
    for pct in S2_INCREMENTS:
        if args.resume and resume_from_pct >= 0 and pct <= resume_from_pct:
            if is_main():
                log.info(f"  [SKIP] {pct}% — already completed")
            continue

        if is_main():
            log.info(f"\n{'─'*60}")
            log.info(f"Increment {pct}% real data  ({args.dataset})")
            n_train_imgs = max(1, int(len(train_ds) * pct / 100)) if pct > 0 else 0
            log.info(f"Training images this increment: {n_train_imgs}")

        loader = _make_subset_loader(train_ds, pct, batch_size, cfg["experiment"]["seed"],
                                     world_size, rank)

        if loader is not None:
            model.train()
            for ep in range(S2_EPOCHS_PER_INC):
                if world_size > 1 and hasattr(loader.sampler, "set_epoch"):
                    loader.sampler.set_epoch(ep)
                ep_loss = 0.0
                n_steps = 0
                for step, batch in enumerate(loader):
                    loss_val = _adapt_step(model, batch, optimizer, scaler, step, device)
                    ep_loss += loss_val
                    n_steps += 1
                    global_step += 1
                ep_loss /= max(n_steps, 1)
                if is_main():
                    log.info(f"  [{pct}% | ep {ep+1}/{S2_EPOCHS_PER_INC}] loss={ep_loss:.4f}")

        # Validate on real val split — ALL ranks run forward (DDP); torchmetrics
        # MeanAveragePrecision syncs state at compute() under torch.distributed.
        if world_size > 1 and hasattr(val_loader.sampler, "set_epoch"):
            val_loader.sampler.set_epoch(pct + 10_000)

        val_metrics = _validate(model, val_loader, device, world_size, rank)

        if is_main():
            map_val  = float(val_metrics.get("mAP50_95", 0.0))
            map50    = float(val_metrics.get("mAP50",    0.0))
            f1_ped   = float(val_metrics.get("F1_pedestrian", 0.0))
            pivot_ok = f1_ped >= S2_PEDESTRIAN_PIVOT

            bridge_tracker.update(pct, map_val)

            log.info(
                f"  [{pct}% val] mAP50={map50:.3f}  mAP50:95={map_val:.3f}  "
                f"F1_ped={f1_ped:.3f}  pivot={'PASS' if pivot_ok else 'FAIL'}"
            )
            if not pivot_ok:
                log.warning(f"  [PEDESTRIAN PIVOT] F1={f1_ped:.3f} < {S2_PEDESTRIAN_PIVOT}")

            payload = {
                "epoch":          pct,
                "pct_real":       pct,
                "arch":           args.arch,
                "level":          args.level,
                "dataset":        args.dataset,
                "model":          (model.module if hasattr(model, "module") else model).state_dict(),
                "optimizer":      optimizer.state_dict(),
                "scaler":         scaler.state_dict(),
                "val_metrics":    val_metrics,
                "bridge_summary": bridge_tracker.summary(),
                "run_tag":        run_tag,
                "generated_utc":  datetime.now(timezone.utc).isoformat(),
            }
            ckpt_name = f"{args.arch}_{args.level}_{args.dataset}_adapted_{pct:03d}pct.pt"
            _save_ckpt(weight_dir / ckpt_name, payload)

            log_d = {
                f"s2/{args.dataset}/pct_real":  pct,
                f"s2/{args.dataset}/mAP50":     map50,
                f"s2/{args.dataset}/mAP50_95":  map_val,
                f"s2/{args.dataset}/F1_ped":    f1_ped,
            }
            if writer:
                for k, v in log_d.items():
                    writer.add_scalar(k, v, pct)
            if mlflow_run:
                try:
                    mlflow_run.log_metrics(log_d, step=pct)
                except Exception:
                    pass

        if world_size > 1:
            dist.barrier()

    # ── Final summary ──────────────────────────────────────────────────────────
    if is_main():
        summary = bridge_tracker.summary()
        log.info("\n" + "=" * 64)
        log.info("STAGE 2 COMPLETE")
        log.info(f"Run           : {run_name}")
        log.info(f"Eff. Bridge   : {summary['efficiency_bridge_pct']}% real data")
        log.info("Increment history:")
        for p2, mv in summary["increment_history"]:
            log.info(f"  {p2:3d}%  mAP50:95={mv:.4f}")

        final_name = f"{args.arch}_{args.level}_{args.dataset}_adapted_final.pt"
        m = model.module if hasattr(model, "module") else model
        final_payload = {
            "model":          m.state_dict(),
            "arch":           args.arch,
            "level":          args.level,
            "dataset":        args.dataset,
            "bridge_summary": summary,
            "run_tag":        run_tag,
            "generated_utc":  datetime.now(timezone.utc).isoformat(),
        }
        _save_ckpt(weight_dir / final_name, final_payload)

        # Write efficiency bridge JSON summary
        report_dir = workspace / "phase1_model_training" / "outputs" / "eval_reports" / run_tag
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{args.arch}_{args.level}_{args.dataset}_stage2_bridge.json"
        report_path.write_text(json.dumps({
            "run": run_name, "run_tag": run_tag,
            "arch": args.arch, "level": args.level, "dataset": args.dataset,
            "efficiency_bridge_pct": summary["efficiency_bridge_pct"],
            "increment_history": summary["increment_history"],
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }, indent=2))
        log.info(f"Bridge report -> {report_path}")

        if mlflow_run:
            try:
                mlflow_run.log_metric("efficiency_bridge_pct",
                                      summary["efficiency_bridge_pct"] or -1)
                mlflow_run.log_artifact(str(weight_dir / final_name))
                mlflow_run.log_artifact(str(report_path))
                mlflow_run.end_run()
            except Exception:
                pass
        if writer:
            writer.close()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
