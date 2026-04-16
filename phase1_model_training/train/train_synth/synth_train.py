# -*- coding: utf-8 -*-
"""
synth_train.py — Synthetic-Only DINO & Faster R-CNN Training Pipeline

Trains on 100% of the selected synthetic cohort, validates on 100% of the KITTI
training split each epoch. Saves run_summary.json and best epoch per_image_results.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Optional

import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from augment import DetectionAugment, DINOMultiCrop, mixup_batch
from dataset import make_loader
from lidar_projection import LiDARProjector, verify_detections_batch, lidar_verification_stats
from metrics import BTLMetrics
from model_factory import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# KITTI class -> BTL category_id mapping
KITTI_TO_BTL: dict[str, int] = {
    "Car":            1,
    "Van":            1,
    "Pedestrian":     2,
    "Person_sitting": 2,
    "Truck":          3,
}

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

def set_seed(seed: int, level_str: str = "L1"):
    # Add an entropy offset based on Level (L1=0, L2=1000, L3=2000)
    level_offset = (int(level_str[1]) - 1) * 1000 if len(level_str) > 1 else 0
    final_seed = seed + level_offset
    random.seed(final_seed)
    np.random.seed(final_seed)
    torch.manual_seed(final_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(final_seed)
    return final_seed

def _gpu_telemetry() -> str:
    """Simple GPU telemetry string."""
    try:
        import subprocess
        res = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        temp, vram = res.stdout.strip().split(", ")
        return f" | temp={temp}C | vram={vram}MB"
    except: return ""

def load_protocol(workspace: Path) -> dict:
    import yaml
    cfg_path = workspace / "phase1_model_training" / "configs" / "protocol.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)

# ---------------------------------------------------------------------------
# Letterbox Resize (shared with dataset.py)
# ---------------------------------------------------------------------------

def _letterbox(img: Image.Image, target_size: tuple[int, int]) -> tuple[Image.Image, float, int, int]:
    w, h    = img.size
    th, tw  = target_size
    scale   = min(tw / w, th / h)
    nw, nh  = int(w * scale), int(h * scale)
    img_resized = img.resize((nw, nh), Image.BILINEAR)
    padded_img  = Image.new("RGB", (tw, th), (0, 0, 0))
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    padded_img.paste(img_resized, (ox, oy))
    return padded_img, scale, ox, oy


# ---------------------------------------------------------------------------
# KITTI Dataset (100% Validation)
# ---------------------------------------------------------------------------
class KITTIDataset(Dataset):
    
    def __init__(self, img_dir: Path, lbl_dir: Path, target_size: tuple[int, int]):
        self.img_paths = sorted(list(img_dir.glob("*.png")))
        self.lbl_dir = lbl_dir
        self.IMG_SIZE = target_size
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std =[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        lbl_path = self.lbl_dir / img_path.with_suffix(".txt").name
        
        img = Image.open(img_path).convert("RGB")
        img_padded, scale, ox, oy = _letterbox(img, self.IMG_SIZE)
        img_t = self.transform(img_padded)
        
        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) < 9:
                    continue
                cls_str = parts[0]
                btl_id = KITTI_TO_BTL.get(cls_str)
                if btl_id is None:
                    continue
                x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                # Scale and offset for letterbox consistency
                x1 = x1 * scale + ox
                y1 = y1 * scale + oy
                x2 = x2 * scale + ox
                y2 = y2 * scale + oy
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(btl_id)
                    
        targets = {
            "boxes":  torch.tensor(boxes,  dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)   if labels else torch.zeros((0,),  dtype=torch.int64),
            "filename": img_path.name
        }
        return img_t, targets

def _kitti_collate(batch):
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets

def make_kitti_loader(data_dir: Path, batch_size: int, target_size: tuple[int, int], num_workers: int = 4) -> Optional[DataLoader]:
    img_dir = data_dir / "real" / "kitti" / "training" / "image_2"
    lbl_dir = data_dir / "real" / "kitti" / "training" / "label_2"
    
    if not img_dir.exists():
        log.warning(f"KITTI image_2 not found at {img_dir}")
        return None
        
    dataset = KITTIDataset(img_dir, lbl_dir, target_size=target_size)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False) if is_ddp() else None
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=_kitti_collate,
    )

def _find_local_tars(data_dir: Path, cohort_name: str) -> list[str]:
    base = (data_dir / "cache" / "btl" / "phase0_final" / cohort_name).resolve()
    tars = sorted(base.rglob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"CRITICAL HPC DATA ERROR: No .tar files found anywhere inside {base}! "
                                f"Peter's folders exist, but nothing in them ends in '.tar'.")
    return [str(s) for s in tars]

# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def train_step(
    model: nn.Module, batch: dict, optimizer: torch.optim.Optimizer,
    scaler: GradScaler, augmentor: DetectionAugment, cfg: dict, step: int,
    device: torch.device, dino_multicrop: Optional[DINOMultiCrop] = None,
) -> tuple[float, bool]:
    images = batch["images"].to(device, non_blocking=True)
    boxes  = [b.to(device) for b in batch["boxes"]]
    labels = [l.to(device) for l in batch["labels"]]

    if dino_multicrop is not None:
        global_images = []
        for img_t in images:
            pil = Image.fromarray((img_t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype("uint8"))
            crops = dino_multicrop(pil)
            global_images.append(crops[0].to(device))
        images = torch.stack(global_images)

    for i in range(len(images)):
        images[i], boxes[i] = augmentor(images[i], boxes[i])

    if cfg["augmentation"]["mixup_alpha"] > 0:
        images, boxes, labels, _ = mixup_batch(images, boxes, labels, alpha=cfg["augmentation"]["mixup_alpha"])

    grad_accum = cfg["training"]["grad_accum_steps"]
    targets = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

    with autocast(enabled=cfg["training"]["amp"]):
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values()) / grad_accum

    scaler.scale(loss).backward()
    
    # Simple NaN check
    if not torch.isfinite(loss):
        return float('nan'), True

    if (step + 1) % grad_accum == 0:
        scaler.unscale_(optimizer)
        # DETR architecture requires tight 0.1 clipping to survive AMP
        is_dino = "DETR" in str(type(model.module if hasattr(model, 'module') else model))
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1 if is_dino else 10.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return float(loss) * grad_accum, False

# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------
def run_validation(
    model: nn.Module, loader: DataLoader, metrics: BTLMetrics, device: torch.device,
    cfg: dict, lidar_projector: Optional[LiDARProjector] = None, img_w: int = 1024, img_h: int = 768,
    return_per_image: bool = False
) -> tuple[dict[str, float], list[dict]]:
    model.eval()
    metrics.reset()
    per_image_results = []

    with torch.no_grad():
        for i, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            
            with autocast(enabled=cfg["training"]["amp"]):
                outputs = model(images)
            
            if isinstance(outputs, (list, tuple)) and len(outputs) > 0 and isinstance(outputs[0], dict):
                preds = [{
                    "boxes":  o.get("boxes",  torch.zeros((0,4), device=device)),
                    "scores": o.get("scores", torch.zeros(0, device=device)),
                    "labels": o.get("labels", torch.zeros(0, dtype=torch.long, device=device)),
                } for o in outputs]
            else:
                preds = []

            if preds:
                tgts = [{"boxes": tgt["boxes"].to(device), "labels": tgt["labels"].to(device)} for tgt in targets]
                metrics.update(preds, tgts)
                
                if return_per_image:
                    from torchmetrics.detection.mean_ap import MeanAveragePrecision
                    for pred, tgt in zip(preds, targets):
                        single_metric = MeanAveragePrecision(iou_type="bbox", 
                            iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                            class_metrics=True).to(device)
                        single_metric.update([pred], [{"boxes": tgt["boxes"].to(device), "labels": tgt["labels"].to(device)}])
                        raw = single_metric.compute()
                        
                        img_res = {
                            "filename": tgt.get("filename", "unknown"),
                            "mAP50": float(raw.get("map_50", 0.0)),
                            "mAP50_95": float(raw.get("map", 0.0)),
                            "num_gt_boxes": len(tgt["boxes"]),
                            "num_pred_boxes": len(pred["boxes"])
                        }
                        
                        CLASS_NAMES = ["car", "pedestrian", "truck"]
                        per_ap = raw.get("map_per_class", torch.zeros(len(CLASS_NAMES)))
                        per_ar = raw.get("mar_100_per_class", torch.zeros(len(CLASS_NAMES)))
                        
                        # Fix 0-d tensor len() crash if torchmetrics returns a scalar for a single class image
                        per_ap = torch.atleast_1d(per_ap) if isinstance(per_ap, torch.Tensor) else torch.tensor([per_ap])
                        per_ar = torch.atleast_1d(per_ar) if isinstance(per_ar, torch.Tensor) else torch.tensor([per_ar])
                        
                        for idx, name in enumerate(CLASS_NAMES):
                            ap = float(per_ap[idx]) if idx < len(per_ap) else 0.0
                            ar = float(per_ar[idx]) if idx < len(per_ar) else 0.0
                            f1 = 2 * ap * ar / (ap + ar + 1e-6)
                            img_res[f"AP50_{name}"] = ap
                            img_res[f"F1_{name}"] = f1
                            
                        per_image_results.append(img_res)

    result = metrics.compute()
    return result, per_image_results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["faster_rcnn", "dino"])
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--data_dir", default=None, type=str, help="Path to Datasets root (if outside workspace)")
    ap.add_argument("--epochs", type=int, default=-1)
    ap.add_argument("--resume", type=str, default=None)
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    # Support decoupled data directory for HPC
    data_dir = Path(args.data_dir).resolve() if args.data_dir else workspace / "Datasets"
    
    cfg = load_protocol(workspace)
    
    # --- DINO Out-of-Memory Mitigation ---
    # ViT attention maps scale quadratically with image size. 
    # To fit high-res images on 24GB GPUs, we lower batch size and mathematically compensate with gradient accumulation.
    if args.arch == "dino":
        old_bs = cfg["training"]["base_batch_size"]
        new_bs = min(4, old_bs)  # Force a max batch size of 4 for DINO
        cfg["training"]["grad_accum_steps"] *= max(1, old_bs // new_bs)
        cfg["training"]["base_batch_size"] = new_bs
    if args.epochs == -1:
        args.epochs = cfg["experiment"]["epochs"]

    if torch.cuda.device_count() > 1 and "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank())
    
    device = torch.device(f"cuda:{local_rank()}" if torch.cuda.is_available() else "cpu")
    num_gpus = max(world_size(), 1)
    
    run_name = f"{args.arch}_{args.level}"
    out_dir = workspace / "phase1_model_training" / "train_synth" / "results"
    
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Starting {run_name} (Synthetic-Only)")

    set_seed(cfg["experiment"]["seed"] + local_rank(), level_str=args.level)

    cohort = cfg["data"]["cohorts"][args.level]
    tar_paths = _find_local_tars(data_dir, cohort["name"])
    
    H, W = cfg["data"]["image_size"]
    train_loader = make_loader(
        tar_paths, target_size=(H, W), level=args.level,
        batch_size=cfg["training"]["base_batch_size"], num_workers=4
    )
    
    val_loader = make_kitti_loader(
        data_dir, batch_size=cfg["training"]["base_batch_size"], target_size=(H, W), num_workers=2
    )

    model = build_model(args.arch, pretrained=True).to(device)
    if is_ddp():
        model = DDP(model, device_ids=[local_rank()], find_unused_parameters=True)

    base_vbatch   = 64
    actual_vbatch = cfg["training"]["base_batch_size"] * num_gpus * cfg["training"]["grad_accum_steps"]
    scale         = actual_vbatch / base_vbatch
    base_lr       = cfg["training"]["lr"]
    scaled_lr     = base_lr * scale
    wd            = cfg["training"]["weight_decay"]
    warmup_epochs = cfg["training"]["warmup_epochs"]

    raw_model = model.module if is_ddp() else model

    # -------------------------------------------------------------------
    # Per-architecture optimizer (isolates dataset effects from optimizer
    # sensitivity — methodologically clean for cross-arch comparison).
    # -------------------------------------------------------------------
    if args.arch == "faster_rcnn":
        # SGD with differential LR: backbone at 10× lower rate than heads.
        try:
            backbone_params = list(raw_model.backbone.parameters())
            backbone_ids    = {id(p) for p in backbone_params}
            head_params     = [p for p in raw_model.parameters() if id(p) not in backbone_ids]
            param_groups = [
                {"params": backbone_params, "lr": scaled_lr * 0.1},
                {"params": head_params,     "lr": scaled_lr},
            ]
        except AttributeError:
            param_groups = [{"params": model.parameters(), "lr": scaled_lr}]
        optimizer = torch.optim.SGD(
            param_groups,
            momentum=cfg["training"]["momentum"],
            nesterov=cfg["training"]["nesterov"],
            weight_decay=wd,
        )
    else:  # dino — AdamW is standard for transformer-based detectors
        try:
            backbone_params = list(raw_model.model.backbone.parameters())
            backbone_ids    = {id(p) for p in backbone_params}
            other_params    = [p for p in raw_model.parameters() if id(p) not in backbone_ids]
            param_groups = [
                {"params": backbone_params, "lr": 1e-5 * scale},   # pretrained backbone
                {"params": other_params,    "lr": 1e-4 * scale},   # transformer + heads
            ]
        except AttributeError:
            param_groups = [{"params": model.parameters(), "lr": 1e-4 * scale}]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)

    # Composed warmup + cosine schedule (single LambdaLR, no discontinuity)
    def _lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)   # linear ramp
        progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))   # cosine decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = GradScaler(enabled=cfg["training"]["amp"])
    augmentor = DetectionAugment()
    
    dino_multicrop = None
    if args.arch == "dino":
        mc_cfg = cfg["augmentation"]["dino_multicrop"]
        dino_multicrop = DINOMultiCrop(
            global_scale=tuple(mc_cfg["global_scale"]),
            local_scale=tuple(mc_cfg["local_scale"]),
            n_local=mc_cfg["local_crops"]
        )
    
    metrics = BTLMetrics(device, num_gpus=num_gpus)
    metrics.start_timer()

    best_map = -1.0
    best_results, best_epoch = None, -1
    epoch_hist = []
    start_epoch = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        _raw = model.module if is_ddp() else model
        _raw.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt: scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_map = ckpt.get("best_map", -1.0)
        if is_main(): log.info(f"Resumed from {args.resume} at epoch {start_epoch}")

    # Training Loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        step = -1
        
        for step, batch in enumerate(train_loader):
            loss, is_nan = train_step(model, batch, optimizer, scaler, augmentor, cfg, step, device, dino_multicrop=dino_multicrop)
            if is_nan:
                if is_main(): log.error("NaN detected. Saving Emergency Checkpoint.")
                m = model.module if is_ddp() else model
                torch.save({"epoch": epoch, "model": m.state_dict(), "optimizer": optimizer.state_dict()}, out_dir / f"{run_name}_emergency.pt")
                return
            epoch_loss += loss
                
        scheduler.step()
        epoch_loss /= max(step + 1, 1)

        val_results, _ = run_validation(model, val_loader, metrics, device, cfg, return_per_image=False)
        current_map = val_results["mAP50_95"]
        epoch_hist.append({"epoch": epoch + 1, "train_loss": epoch_loss, "val_mAP50": val_results["mAP50"], "val_mAP50_95": current_map})

        if is_main():
            log.info(f"Epoch {epoch+1:03d}/{args.epochs} | loss={epoch_loss:.4f} | "
                     f"val_mAP50={val_results['mAP50']:.3f} | val_mAP50_95={current_map:.3f}{_gpu_telemetry()}")

        if current_map > best_map:
            best_map, best_epoch = current_map, epoch + 1
            best_results = val_results.copy()
            if is_main():
                m = model.module if is_ddp() else model
                torch.save({"epoch": epoch, "model": m.state_dict(), "optimizer": optimizer.state_dict(), "best_map": best_map}, out_dir / f"{run_name}_best_model_tmp.pt")

    # -----------------------------------------------------------------------
    # Finalize
    # -----------------------------------------------------------------------
    if is_main():
        if best_epoch != -1 and (out_dir / f"{run_name}_best_model_tmp.pt").exists():
            m = model.module if is_ddp() else model
            m.load_state_dict(torch.load(out_dir / f"{run_name}_best_model_tmp.pt", map_location=device, weights_only=True))
            os.remove(out_dir / f"{run_name}_best_model_tmp.pt")
            
            _, per_image = run_validation(model, val_loader, metrics, device, cfg, return_per_image=True)
            
            final_metrics = metrics.compute()
            pi_json = {
                "arch": args.arch,
                "level": args.level,
                "best_epoch": best_epoch,
                "validation_dataset": "KITTI",
                "training_time_s": final_metrics["training_time_s"],
                "gpu_hours_total": final_metrics["gpu_hours_total"],
                "images": per_image
            }
            (out_dir / f"{run_name}_per_image_results.json").write_text(json.dumps(pi_json, indent=2))
        else:
            final_metrics = metrics.compute()
            
        summary = {
            "arch": args.arch,
            "level": args.level,
            "run_name": run_name,
            "epochs_trained": len(epoch_hist),
            "best_epoch": best_epoch,
            "training_time_s": final_metrics["training_time_s"],
            "gpu_hours_total": final_metrics["gpu_hours_total"],
            "num_gpus": num_gpus,
            "validation_dataset": "KITTI",
            "best_val": best_results if best_results else {},
            "epoch_history": epoch_hist
        }
        (out_dir / f"{run_name}_run_summary.json").write_text(json.dumps(summary, indent=2))
        
        log.info(f"Done. Wrote results to {out_dir.relative_to(workspace)}")

    if is_ddp():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
