# -*- coding: utf-8 -*-
"""
synth_pilot.py — Synthetic-Only Eval Pipeline (Pilot Mode)

Runs the pipeline on a small fractional subset of data to test feasibility
and system integrity before launching the massive full training runs.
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

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from augment import DetectionAugment, DINOMultiCrop, mixup_batch
from dataset import make_loader
from lidar_projection import LiDARProjector, verify_detections_batch, lidar_verification_stats
from metrics import BTLMetrics
from models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

KITTI_TO_BTL: dict[str, int] = {
    "Car":            1,
    "Van":            1,
    "Pedestrian":     2,
    "Person_sitting": 2,
    "Truck":          3,
}

def is_ddp() -> bool: return dist.is_available() and dist.is_initialized()
def is_main() -> bool: return not is_ddp() or dist.get_rank() == 0
def local_rank() -> int: return int(os.environ.get("LOCAL_RANK", 0))
def world_size() -> int: return dist.get_world_size() if is_ddp() else 1

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_protocol(workspace: Path) -> dict:
    import yaml
    with open(workspace / "phase1_model_training" / "configs" / "protocol.yaml") as f:
        return yaml.safe_load(f)

# ---------------------------------------------------------------------------
# KITTI Dataset (Subset Validation)
# ---------------------------------------------------------------------------
class KITTIDataset(Dataset):
    IMG_SIZE = (640, 640)
    
    def __init__(self, img_dir: Path, lbl_dir: Path, subset_ratio: float = 1.0):
        all_paths = sorted(list(img_dir.glob("*.png")))
        n_subset = max(1, int(len(all_paths) * subset_ratio))
        self.img_paths = all_paths[:n_subset]
        self.lbl_dir = lbl_dir
        
        self.transform = T.Compose([
            T.ToTensor(), T.Resize(self.IMG_SIZE, antialias=True),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self): return len(self.img_paths)

    def __getitem__(self, idx: int):
        from PIL import Image
        img_path = self.img_paths[idx]
        lbl_path = self.lbl_dir / img_path.with_suffix(".txt").name
        
        img = Image.open(img_path).convert("RGB")
        w_orig, h_orig = img.width, img.height
        img_t = self.transform(img)
        
        sx, sy = self.IMG_SIZE[1] / w_orig, self.IMG_SIZE[0] / h_orig
        
        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) >= 9:
                    btl_id = KITTI_TO_BTL.get(parts[0])
                    if btl_id:
                        x1, y1 = float(parts[4]) * sx, float(parts[5]) * sy
                        x2, y2 = float(parts[6]) * sx, float(parts[7]) * sy
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(btl_id)
                            
        targets = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "filename": img_path.name
        }
        return img_t, targets

def _kitti_collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]

def make_kitti_loader(data_dir: Path, batch_size: int, subset_ratio: float, num_workers: int = 4):
    img_dir = data_dir / "real" / "kitti" / "training" / "image_2"
    lbl_dir = data_dir / "real" / "kitti" / "training" / "label_2"
    if not img_dir.exists(): return None
        
    dataset = KITTIDataset(img_dir, lbl_dir, subset_ratio=subset_ratio)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False) if is_ddp() else None
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False, 
                      num_workers=num_workers, pin_memory=True, collate_fn=_kitti_collate)

def _find_local_tars(data_dir: Path, cohort_name: str, subset_ratio: float) -> list[str]:
    base = (data_dir / "cache" / "btl" / "phase0_final" / cohort_name).resolve()
    # Use rglob to recursively search, in case Peter nested them inside extra 'data' folders
    tars = sorted(base.rglob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"CRITICAL HPC DATA ERROR: No .tar files found anywhere inside {base}! "
                                f"Peter's folders exist, but nothing in them ends in '.tar'.")
    # Restrict directly to subset of TAR shards for faster iteration
    n_subset = max(1, int(len(tars) * subset_ratio))
    return [str(s) for s in tars[:n_subset]]

def train_step(model, batch, optimizer, scaler, augmentor, cfg, step, device, dino_multicrop=None):
    images = batch["images"].to(device, non_blocking=True)
    boxes  = [b.to(device) for b in batch["boxes"]]
    labels = [l.to(device) for l in batch["labels"]]

    if dino_multicrop:
        from PIL import Image as PILImage
        global_images = []
        for img_t in images:
            pil = PILImage.fromarray((img_t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype("uint8"))
            global_images.append(dino_multicrop(pil)[0].to(device))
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
    
    if not torch.isfinite(loss): return float('nan'), True

    if (step + 1) % grad_accum == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return float(loss) * grad_accum, False

def run_validation(model, loader, metrics, device, cfg, return_per_image=False):
    model.eval()
    metrics.reset()
    per_image_results = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            with autocast(enabled=cfg["training"]["amp"]):
                outputs = model(images)
            
            if isinstance(outputs, (list, tuple)) and len(outputs) > 0 and isinstance(outputs[0], dict):
                preds = [{"boxes": o.get("boxes", torch.zeros((0,4), device=device)),
                          "scores": o.get("scores", torch.zeros(0, device=device)),
                          "labels": o.get("labels", torch.zeros(0, dtype=torch.long, device=device))} for o in outputs]
            else: preds = []

            if preds:
                tgts = [{"boxes": tgt["boxes"].to(device), "labels": tgt["labels"].to(device)} for tgt in targets]
                metrics.update(preds, tgts)
                
                if return_per_image:
                    from torchmetrics.detection.mean_ap import MeanAveragePrecision
                    for pred, tgt in zip(preds, targets):
                        sm = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5, 0.95], class_metrics=True).to(device)
                        sm.update([pred], [{"boxes": tgt["boxes"].to(device), "labels": tgt["labels"].to(device)}])
                        raw = sm.compute()
                        per_image_results.append({
                            "filename": tgt.get("filename", "unknown"),
                            "mAP50": float(raw.get("map_50", 0.0)),
                            "num_gt_boxes": len(tgt["boxes"]),
                            "num_pred_boxes": len(pred["boxes"])
                        })

    return metrics.compute(), per_image_results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["faster_rcnn", "dino"])
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--data_dir", default=None, type=str, help="Path to Datasets root (if outside workspace)")
    ap.add_argument("--epochs", type=int, default=10, help="Fewer epochs for pilot runs")
    ap.add_argument("--subset_ratio", type=float, default=0.1, help="Fraction of dataset to use (default: 10%)")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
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

    if torch.cuda.device_count() > 1 and "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank())
    
    device = torch.device(f"cuda:{local_rank()}" if torch.cuda.is_available() else "cpu")
    num_gpus = max(world_size(), 1)
    
    run_name = f"{args.arch}_{args.level}_pilot"
    out_dir = workspace / "phase1_model_training" / "train_synth" / "results"
    
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"Starting PILOT RUN: {run_name} (Ratio: {args.subset_ratio})")

    set_seed(cfg["experiment"]["seed"] + local_rank())

    cohort = cfg["data"]["cohorts"][args.level]
    tar_paths = _find_local_tars(data_dir, cohort["name"], args.subset_ratio)
    
    H, W = cfg["data"]["image_size"]
    train_loader = make_loader(tar_paths, target_size=(H, W), level=args.level, batch_size=cfg["training"]["base_batch_size"])
    val_loader = make_kitti_loader(data_dir, batch_size=cfg["training"]["base_batch_size"], subset_ratio=args.subset_ratio)

    model = build_model(args.arch, pretrained=True).to(device)
    if is_ddp(): model = DDP(model, device_ids=[local_rank()], find_unused_parameters=True)

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["training"]["lr"], momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=cfg["training"]["amp"])
    augmentor = DetectionAugment()

    metrics = BTLMetrics(device, num_gpus=num_gpus)
    metrics.start_timer()

    best_map = -1.0
    best_results, best_epoch = None, -1
    epoch_hist = []
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        
        for step, batch in enumerate(train_loader):
            loss, is_nan = train_step(model, batch, optimizer, scaler, augmentor, cfg, step, device)
            if is_nan:
                if is_main(): log.error("NaN detected. Aborting training.")
                break
            epoch_loss += loss
            
        scheduler.step()
        epoch_loss /= max(step + 1, 1)

        val_results, _ = run_validation(model, val_loader, metrics, device, cfg)
        current_map = val_results["mAP50_95"]
        epoch_hist.append({"epoch": epoch + 1, "train_loss": epoch_loss, "val_mAP50": val_results["mAP50"]})

        if is_main():
            log.info(f"Epoch {epoch+1:03d}/{args.epochs} | loss={epoch_loss:.4f} | val_mAP50={val_results['mAP50']:.3f} | val_mAP50_95={current_map:.3f}")

        if current_map > best_map:
            best_map = current_map
            best_epoch, best_results = epoch + 1, val_results.copy()
            if is_main():
                torch.save((model.module if is_ddp() else model).state_dict(), out_dir / f"{run_name}_best.pt")

    if is_main():
        if best_epoch != -1 and (out_dir / f"{run_name}_best.pt").exists():
            (model.module if is_ddp() else model).load_state_dict(torch.load(out_dir / f"{run_name}_best.pt", map_location=device, weights_only=True))
            os.remove(out_dir / f"{run_name}_best.pt")
            _, per_image = run_validation(model, val_loader, metrics, device, cfg, return_per_image=True)
            
            final_metrics = metrics.compute()
            pi_json = {"arch": args.arch, "level": args.level, "best_epoch": best_epoch, "training_time_s": final_metrics["training_time_s"], "images": per_image}
            (out_dir / f"{run_name}_per_image_results.json").write_text(json.dumps(pi_json, indent=2))
            
        summary = {"run_name": run_name, "best_epoch": best_epoch, "gpu_hours_total": metrics.compute()["gpu_hours_total"], "best_val": best_results}
        (out_dir / f"{run_name}_run_summary.json").write_text(json.dumps(summary, indent=2))
        log.info("Pilot process completed successfully.")

    if is_ddp(): dist.destroy_process_group()

if __name__ == "__main__":
    main()
