# -*- coding: utf-8 -*-
"""
btl_stage1_yolov10.py — BTL Phase 1: Synthetic Foundation Training (YOLOv10 Head).

Architecture-specific execution head extracted from btl_stage1_foundation.py.
Hard-locked to YOLOv10m; all BTL++ protocol hyperparameters are immutable.

BTL++ Protocol Lock
-------------------
  Epochs       : 100 (10-epoch linear warmup + cosine decay)
  Mixup        : alpha=0.2, applied at image + label level (MANDATORY)
  Optimizer    : SGD, momentum=0.9, Nesterov=True, weight_decay=5e-4
  Virtual batch: 64  (8 per GPU × 2 GPUs × 4 accumulation steps)
  Early stop   : patience=15 epochs
  AMP          : Float16 GradScaler
  NaN Watchdog : 3-strike abort with emergency checkpoint

Features
--------
  DDP + AMP            : DistributedDataParallel + GradScaler (Dual RTX A5500)
  Gradient accumulation: virtual batch >= 64 always maintained
  Gradient clipping    : max_norm=10 prevents divergence
  Dual observability   : MLflow (local artifacts) + W&B (live visualization)
  Hardware telemetry   : GPU temp + VRAM logged every epoch
  Early stopping       : halts if val mAP does not improve for 15 epochs
  Level physics        : L1=linear, L2=Drago(b=0.85), L3=raw+LiDAR
  NaN watchdog         : 3-strike abort; saves emergency checkpoint each strike
  Checkpoint integrity : SHA-256 hash verified before handover to FC Reinit
  Resume               : --resume <checkpoint.pt> restarts from any epoch
  WebDataset shards    : exclusive TAR shard loader for 7,539-image cohorts

Usage
-----
  # Single GPU (test)
  python phase1_model_training/train/btl_stage1_yolov10.py \\
      --level L2 --workspace .

  # Dual GPU (A5500 production)
  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_yolov10.py \\
      --level L2 --workspace .

Outputs
-------
  phase1_model_training/outputs/weights/yolov10_{level}_foundation.pt
  phase1_model_training/outputs/runs/yolov10_{level}/  (TensorBoard)
  mlflow/                                               (local MLflow store)
  W&B dashboard                                         (wandb.ai)

Scientific SSOT
---------------
  Do NOT modify protocol constants defined in this file without updating
  phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md and the SSOT
  btl_stage1_foundation.py simultaneously.
"""

from __future__ import annotations

import argparse
import hashlib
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
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from augment import DetectionAugment, mixup_batch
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

# ---------------------------------------------------------------------------
# BTL++ Protocol Constants — DO NOT MODIFY without updating SSOT
# ---------------------------------------------------------------------------
ARCH              = "yolov10"       # hard-locked architecture
BTL_EPOCHS        = 100             # total training epochs
BTL_WARMUP_EPOCHS = 10              # linear warmup length
BTL_MIXUP_ALPHA   = 0.2             # Mixup alpha (mandatory)
BTL_MOMENTUM      = 0.9             # SGD momentum
BTL_NESTEROV      = True            # Nesterov acceleration
BTL_WEIGHT_DECAY  = 5e-4            # L2 regularization
BTL_BASE_BATCH    = 8               # per-GPU batch size
BTL_GRAD_ACCUM    = 4               # gradient accumulation steps
BTL_VIRTUAL_BATCH = 64              # = BTL_BASE_BATCH × n_gpus × BTL_GRAD_ACCUM
BTL_EARLY_STOP    = 15              # early stopping patience
BTL_AMP           = True            # Float16 GradScaler
BTL_NAN_STRIKES   = 3              # NaN watchdog abort threshold
BTL_GRAD_CLIP     = 10.0            # max gradient norm
BTL_DDP_BACKEND   = "nccl"          # multi-GPU backend


# ---------------------------------------------------------------------------
# Observability helpers
# ---------------------------------------------------------------------------

def _mlflow_run_id_path(workspace: Path, run_name: str) -> Path:
    return workspace / "mlflow" / f"{run_name}.run_id"


def _init_mlflow(cfg: dict, run_name: str, workspace: Path):
    try:
        import mlflow
        mlflow_dir = workspace / "mlflow"
        mlflow_dir.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"file://{mlflow_dir}")
        mlflow.set_experiment(cfg["experiment"]["name"])

        run_id_path = _mlflow_run_id_path(workspace, run_name)
        existing_run_id = run_id_path.read_text().strip() if run_id_path.is_file() else None
        mlflow.start_run(run_name=run_name, run_id=existing_run_id)
        run_id_path.write_text(mlflow.active_run().info.run_id)

        mlflow.log_params({
            "arch":                ARCH,
            "level":               run_name.split("_")[1],
            "epochs":              BTL_EPOCHS,
            "lr":                  cfg["training"]["lr"],
            "weight_decay":        BTL_WEIGHT_DECAY,
            "momentum":            BTL_MOMENTUM,
            "nesterov":            BTL_NESTEROV,
            "batch_size":          BTL_BASE_BATCH,
            "grad_accum":          BTL_GRAD_ACCUM,
            "virtual_batch":       BTL_VIRTUAL_BATCH,
            "mixup_alpha":         BTL_MIXUP_ALPHA,
            "amp":                 BTL_AMP,
            "image_size":          str(cfg["data"]["image_size"]),
            "early_stop_patience": BTL_EARLY_STOP,
            "nan_strike_limit":    BTL_NAN_STRIKES,
        })
        log.info("MLflow initialized")
        return mlflow
    except Exception as e:
        log.warning(f"MLflow init failed (non-fatal): {e}")
        return None


def _init_wandb(cfg: dict, run_name: str):
    try:
        import wandb
        wandb.init(
            project=cfg["experiment"]["name"],
            name=run_name,
            config={
                "arch":             ARCH,
                "lr":               cfg["training"]["lr"],
                "weight_decay":     BTL_WEIGHT_DECAY,
                "momentum":         BTL_MOMENTUM,
                "nesterov":         BTL_NESTEROV,
                "batch_size":       BTL_BASE_BATCH,
                "grad_accum":       BTL_GRAD_ACCUM,
                "virtual_batch":    BTL_VIRTUAL_BATCH,
                "mixup_alpha":      BTL_MIXUP_ALPHA,
                "epochs":           BTL_EPOCHS,
                "image_size":       cfg["data"]["image_size"],
                "amp":              BTL_AMP,
                "nan_strike_limit": BTL_NAN_STRIKES,
            },
            resume="allow",
        )
        log.info("W&B initialized")
        return wandb
    except Exception as e:
        log.warning(f"W&B init failed (non-fatal): {e}")
        return None


def _log_metrics(mlflow, wandb, metrics: dict, step: int):
    if mlflow:
        try:
            mlflow.log_metrics(metrics, step=step)
        except Exception:
            pass
    if wandb:
        try:
            wandb.log(metrics, step=step)
        except Exception:
            pass


def _gpu_telemetry() -> dict[str, float]:
    telemetry = {}
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,temperature.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.strip().splitlines():
            idx, temp, mem_used, mem_total = [x.strip() for x in line.split(",")]
            telemetry[f"gpu{idx}_temp_c"]       = float(temp)
            telemetry[f"gpu{idx}_vram_used_mb"]  = float(mem_used)
            telemetry[f"gpu{idx}_vram_total_mb"] = float(mem_total)
            telemetry[f"gpu{idx}_vram_pct"]      = float(mem_used) / max(float(mem_total), 1) * 100
    except Exception:
        pass
    return telemetry


# ---------------------------------------------------------------------------
# Checkpoint integrity
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_checkpoint(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    digest = _sha256(path)
    sidecar = path.with_suffix(".sha256")
    sidecar.write_text(digest)
    log.info(f"  checkpoint -> {path.name}  sha256={digest[:12]}...")
    return digest


def _verify_checkpoint(path: Path) -> bool:
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        log.warning(f"No sidecar found for {path.name} — skipping integrity check")
        return True
    expected = sidecar.read_text().strip()
    actual   = _sha256(path)
    ok = expected == actual
    if ok:
        log.info(f"  integrity OK: {path.name}")
    else:
        log.error(f"  INTEGRITY FAIL: {path.name} — expected {expected[:12]}, got {actual[:12]}")
    return ok


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_main() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def load_protocol(workspace: Path) -> dict:
    cfg_path = workspace / "phase1_model_training" / "configs" / "protocol.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def find_local_tars(workspace: Path, cohort_name: str) -> list[str]:
    """Find local TAR shards for a cohort (WebDataset .tar shard loader)."""
    base = workspace / "Datasets" / "cache" / "btl" / "phase0_final" / cohort_name
    shards = sorted(base.glob("*.tar"))
    return [str(s) for s in shards]


# ---------------------------------------------------------------------------
# Ultralytics loss batch (inner DetectionModel.loss — wrapper forward ignores targets)
# ---------------------------------------------------------------------------

def _build_yolo_loss_batch(images: torch.Tensor, targets: list[dict], device: torch.device) -> dict:
    """
    Convert (images [B,3,H,W], targets list[{boxes,labels}]) to the dict
    expected by Ultralytics DetectionModel.loss().  BTL dataset labels are
    already 0-indexed (car/ped/truck).
    """
    H, W = images.shape[2], images.shape[3]
    batch_idx_list, cls_list, bbox_list = [], [], []
    for i, tgt in enumerate(targets):
        boxes = tgt["boxes"]
        labels = tgt["labels"]
        n = int(boxes.shape[0])
        if n == 0:
            continue
        batch_idx_list.append(torch.full((n,), float(i), dtype=torch.float32))
        cls_list.append(labels.float())
        x_c = ((boxes[:, 0] + boxes[:, 2]) / 2) / W
        y_c = ((boxes[:, 1] + boxes[:, 3]) / 2) / H
        bw = (boxes[:, 2] - boxes[:, 0]) / W
        bh = (boxes[:, 3] - boxes[:, 1]) / H
        bbox_list.append(torch.stack([x_c, y_c, bw, bh], dim=1))

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list).to(device)
        cls = torch.cat(cls_list).to(device)
        bboxes = torch.cat(bbox_list).to(device)
    else:
        batch_idx = torch.zeros(0, device=device)
        cls = torch.zeros(0, device=device)
        bboxes = torch.zeros((0, 4), device=device)

    return {
        "img": images.to(device, non_blocking=True),
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
    }


def _compute_yolo_loss(model: nn.Module, images: torch.Tensor, targets: list[dict], device: torch.device) -> torch.Tensor:
    """Scalar loss tensor via Ultralytics v8DetectionLoss (same path as btl_stage1_pilot)."""
    batch = _build_yolo_loss_batch(images, targets, device)
    wrapper = model.module if hasattr(model, "module") else model
    inner = wrapper.model
    result = inner.loss(batch)
    if isinstance(result, (tuple, list)):
        return result[0].sum()
    return result.sum()


# ---------------------------------------------------------------------------
# Training step (YOLOv10-specific — DINO multi-crop path removed)
# ---------------------------------------------------------------------------

def train_step(
    model:     nn.Module,
    batch:     dict,
    optimizer: torch.optim.Optimizer,
    scaler:    GradScaler,
    augmentor: DetectionAugment,
    step:      int,
    device:    torch.device,
) -> float:
    images = batch["images"].to(device, non_blocking=True)
    boxes  = [b.to(device) for b in batch["boxes"]]
    labels = [l.to(device) for l in batch["labels"]]

    for i in range(len(images)):
        images[i], boxes[i] = augmentor(images[i], boxes[i])

    # BTL++ MANDATORY: Mixup alpha=0.2 at image + label level
    images, boxes, labels, _ = mixup_batch(
        images, boxes, labels, alpha=BTL_MIXUP_ALPHA
    )

    targets = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

    with autocast(enabled=BTL_AMP):
        loss = _compute_yolo_loss(model, images, targets, device)
        loss = loss / BTL_GRAD_ACCUM

    scaler.scale(loss).backward()

    if (step + 1) % BTL_GRAD_ACCUM == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=BTL_GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return float(loss.detach()) * BTL_GRAD_ACCUM


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------

def run_validation(
    model:           nn.Module,
    loader,
    metrics:         BTLMetrics,
    device:          torch.device,
    cfg:             dict,
    max_batches:     int = 50,
    lidar_projector: Optional[LiDARProjector] = None,
    img_w:           int = 1024,
    img_h:           int = 768,
) -> dict[str, float]:
    """
    Run validation on up to max_batches batches, return metric dict.
    L3: applies LiDAR sensor redundancy filter and logs verification stats.
    """
    model.eval()
    metrics.reset()
    lidar_stats_accum: list[dict] = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            boxes  = [b.to(device) for b in batch["boxes"]]
            labels = [l.to(device) for l in batch["labels"]]

            with autocast(enabled=BTL_AMP):
                preds = _yolo_val_preds_nms(model, images, device)

            tgts = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

            # L3: LiDAR sensor redundancy filter
            if lidar_projector is not None and preds:
                lidar_batch = batch.get("lidar", [None] * len(preds))
                calib_batch = batch.get("meta",  [{}]   * len(preds))
                pred_boxes  = [p["boxes"]  for p in preds]
                pred_scores = [p["scores"] for p in preds]
                verified    = verify_detections_batch(
                    lidar_projector, lidar_batch, calib_batch,
                    pred_boxes, pred_scores, img_w=img_w, img_h=img_h,
                )
                for j, v in enumerate(verified):
                    preds[j]["scores"] = v["scores"]
                lidar_stats_accum.extend(verified)

            if preds:
                metrics.update(preds, tgts)

    result = metrics.compute()

    if lidar_stats_accum:
        result.update(lidar_verification_stats(lidar_stats_accum))

    return result


def _yolo_val_preds_nms(model: nn.Module, images: torch.Tensor, device: torch.device) -> list[dict]:
    """
    ImageNet-normalized tensors: run inner DetectionModel + NMS (not YOLO.predict).
    Returns torchmetrics-style dicts with boxes, scores, labels.
    """
    from ultralytics.utils import nms as u_nms

    wrapper = model.module if hasattr(model, "module") else model
    inner = getattr(wrapper, "model", None)
    if inner is None:
        return []

    imgs = images.detach().float()
    raw = inner(imgs)
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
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
                "boxes": torch.zeros(0, 4, device=device),
                "scores": torch.zeros(0, device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            })
        else:
            lab = d[:, 5].long().clamp(min=0) if d.shape[1] > 5 else torch.zeros(len(d), dtype=torch.long, device=device)
            preds.append({
                "boxes": d[:, :4].to(device),
                "scores": d[:, 4].to(device),
                "labels": lab.to(device),
            })
    B = images.shape[0]
    while len(preds) < B:
        preds.append({
            "boxes": torch.zeros(0, 4, device=device),
            "scores": torch.zeros(0, device=device),
            "labels": torch.zeros(0, dtype=torch.long, device=device),
        })
    return preds[:B]


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience: int = BTL_EARLY_STOP, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = -float("inf")
        self.counter   = 0
        self.triggered = False

    def step(self, metric: float) -> bool:
        if metric > self.best + self.min_delta:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="BTL Stage 1 Foundation Training — YOLOv10 Execution Head"
    )
    # --arch is fixed; accepted as a passthrough for torchrun compatibility
    ap.add_argument("--arch",     default=ARCH, choices=[ARCH],
                    help=f"Architecture (hard-locked to {ARCH})")
    ap.add_argument("--level",    required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--resume",   default=None, type=str)
    ap.add_argument("--no-wandb", action="store_true", help="disable W&B logging")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    cfg       = load_protocol(workspace)

    # DDP init — NCCL backend, torchrun synchronization (Dual RTX A5500)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK",       0))
    world_size = int(os.environ.get("WORLD_SIZE",  1))
    if world_size > 1:
        dist.init_process_group(backend=BTL_DDP_BACKEND)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    set_seed(cfg["experiment"]["seed"] + rank)

    run_name = f"{ARCH}_{args.level}"

    if is_main():
        log.info(f"{'='*64}")
        log.info(f"BTL Stage 1 [YOLOv10]  |  {run_name}  |  GPUs={world_size}  |  device={device}")
        log.info(f"Protocol lock: epochs={BTL_EPOCHS} warmup={BTL_WARMUP_EPOCHS} "
                 f"mixup={BTL_MIXUP_ALPHA} momentum={BTL_MOMENTUM} wd={BTL_WEIGHT_DECAY} "
                 f"vbatch={BTL_VIRTUAL_BATCH} patience={BTL_EARLY_STOP} nan_strikes={BTL_NAN_STRIKES}")
        log.info(f"Level physics: L1=linear | L2=Drago(b=0.85) | L3=raw+LiDAR")
        log.info(f"{'='*64}")

    # Observability (main process only)
    mlflow_run = None
    wandb_run  = None
    writer     = None
    if is_main():
        mlflow_run = _init_mlflow(cfg, run_name, workspace)
        if not args.no_wandb:
            wandb_run = _init_wandb(cfg, run_name)
        runs_dir = workspace / cfg["output"]["runs_dir"] / run_name
        runs_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(runs_dir)

    # Data — WebDataset .tar shard loader (exclusive ingestion path per BTL++)
    cohort    = cfg["data"]["cohorts"][args.level]
    tar_paths = find_local_tars(workspace, cohort["name"])
    if not tar_paths:
        hf_repo   = "evanpetersen919/synthetic-realism-study"
        tar_paths = [f"pipe:curl -sL https://huggingface.co/datasets/{hf_repo}/resolve/main/{cohort['tar_glob']}"]
        if is_main():
            log.warning(f"No local TARs — streaming from HuggingFace ({hf_repo})")

    H, W = cfg["data"]["image_size"]
    train_loader = make_loader(
        tar_paths,
        target_size=(H, W),
        level=args.level,
        batch_size=BTL_BASE_BATCH,
        num_workers=4,
    )
    val_loader = make_loader(
        tar_paths,
        target_size=(H, W),
        level=args.level,
        batch_size=BTL_BASE_BATCH,
        num_workers=2,
        shuffle_buffer=100,
    )

    # Model — YOLOv10m, pretrained backbone, all parameters trainable
    model = build_model(ARCH, pretrained=True).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Linear Scaling Rule: LR scales with effective virtual batch size
    base_vbatch   = BTL_VIRTUAL_BATCH
    actual_vbatch = BTL_BASE_BATCH * world_size * BTL_GRAD_ACCUM
    scaled_lr     = cfg["training"]["lr"] * (actual_vbatch / base_vbatch)
    if is_main() and world_size > 1:
        log.info(f"Linear Scaling Rule: LR {cfg['training']['lr']:.5f} -> {scaled_lr:.5f} "
                 f"(vbatch {base_vbatch} -> {actual_vbatch})")

    # Optimizer — SGD + Nesterov (BTL++ mandate)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=scaled_lr,
        momentum=BTL_MOMENTUM,
        nesterov=BTL_NESTEROV,
        weight_decay=BTL_WEIGHT_DECAY,
    )

    # Scheduler — 10-epoch linear warmup + cosine decay (BTL++ mandate)
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=BTL_WARMUP_EPOCHS,
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(BTL_EPOCHS - BTL_WARMUP_EPOCHS, 1),
        eta_min=scaled_lr * 0.01,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[BTL_WARMUP_EPOCHS],
    )

    # AMP Float16 GradScaler (BTL++ mandate)
    scaler    = GradScaler(enabled=BTL_AMP)
    augmentor = DetectionAugment()
    stopper   = EarlyStopping(patience=BTL_EARLY_STOP)

    lidar_projector = LiDARProjector() if args.level == "L3" else None
    metrics   = BTLMetrics(device)
    start_epoch = 0

    weight_dir = workspace / cfg["output"]["weights_dir"]
    if is_main():
        weight_dir.mkdir(parents=True, exist_ok=True)

    # Resume
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        stopper.best = ckpt.get("best_map", -float("inf"))
        # PRNG state restoration — prevents Mixup/augmentation drift after crash-resume
        if "rng_torch" in ckpt:
            torch.set_rng_state(ckpt["rng_torch"])
        if "rng_cuda" in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        if "rng_numpy" in ckpt:
            np.random.set_state(ckpt["rng_numpy"])
        if "rng_python" in ckpt:
            random.setstate(ckpt["rng_python"])
        if is_main():
            rng_restored = "rng_torch" in ckpt
            log.info(f"Resumed from {args.resume} at epoch {start_epoch} "
                     f"(scheduler={'restored' if 'scheduler' in ckpt else 'reset'}, "
                     f"prng={'restored' if rng_restored else 'reset'})")

    ckpt_interval  = cfg["logging"]["checkpoint_interval"]
    best_map       = stopper.best
    best_ckpt_path = None
    epoch          = start_epoch - 1   # safe default for final-save fallback

    # ---- Training loop -------------------------------------------------------
    for epoch in range(start_epoch, BTL_EPOCHS):
        model.train()
        epoch_loss  = 0.0
        t0          = time.time()
        nan_strikes = 0          # 3-strike NaN watchdog counter (reset per epoch)

        for step, batch in enumerate(train_loader):
            loss = train_step(
                model, batch, optimizer, scaler, augmentor, step, device,
            )

            # --- 3-Strike NaN Watchdog ---
            if np.isnan(loss) or np.isinf(loss):
                nan_strikes += 1
                log.error(
                    f"[NaN WATCHDOG] strike {nan_strikes}/{BTL_NAN_STRIKES} — "
                    f"loss={loss} at epoch {epoch+1} step {step}"
                )
                if is_main():
                    emerg_path = weight_dir / (
                        f"{run_name}_EMERGENCY_epoch{epoch+1:03d}_strike{nan_strikes}.pt"
                    )
                    m = model.module if hasattr(model, "module") else model
                    _save_checkpoint(emerg_path, {
                        "epoch":       epoch,
                        "model":       m.state_dict(),
                        "optimizer":   optimizer.state_dict(),
                        "scheduler":   scheduler.state_dict(),
                        "cfg":         cfg,
                        "nan_strike":  nan_strikes,
                        "nan_at_step": step,
                        "rng_torch":   torch.get_rng_state(),
                        "rng_cuda":    torch.cuda.get_rng_state_all(),
                        "rng_numpy":   np.random.get_state(),
                        "rng_python":  random.getstate(),
                    })
                if nan_strikes >= BTL_NAN_STRIKES:
                    log.error(f"[NaN WATCHDOG] {BTL_NAN_STRIKES} strikes reached — aborting run")
                    break
                # Skip this step's loss accumulation; allow training to continue
                continue

            nan_strikes = 0     # clean step resets strike counter
            epoch_loss += loss

        # Abort epoch loop if NaN strike limit was reached
        if nan_strikes >= BTL_NAN_STRIKES:
            break

        # Cosine+warmup scheduler steps once per epoch
        scheduler.step()
        epoch_loss /= max(step + 1, 1)
        elapsed = time.time() - t0

        # Validation (L3 includes LiDAR sensor redundancy filter)
        val_results = run_validation(
            model, val_loader, metrics, device, cfg,
            lidar_projector=lidar_projector,
            img_w=W, img_h=H,
        )
        current_map = val_results["mAP50_95"]

        if is_main():
            log.info(
                f"[{run_name}] epoch {epoch+1:03d}/{BTL_EPOCHS} | "
                f"loss={epoch_loss:.4f} | mAP50={val_results['mAP50']:.3f} | "
                f"mAP50_95={current_map:.3f} | "
                f"F1_ped={val_results.get('F1_pedestrian', 0):.3f} | "
                f"{elapsed:.1f}s"
            )

            telemetry = _gpu_telemetry()

            log_payload = {
                "train/loss":             epoch_loss,
                "train/lr":               scheduler.get_last_lr()[0],
                "val/mAP50":              val_results["mAP50"],
                "val/mAP50_95":           current_map,
                "val/AP50_car":           val_results.get("AP50_car",        0),
                "val/AP50_ped":           val_results.get("AP50_pedestrian", 0),
                "val/AP50_truck":         val_results.get("AP50_truck",      0),
                "val/F1_car":             val_results.get("F1_car",          0),
                "val/F1_ped":             val_results.get("F1_pedestrian",   0),
                "val/F1_truck":           val_results.get("F1_truck",        0),
                "val/ped_pivot_ok":       val_results.get("pedestrian_pivot_ok",  0),
                "val/lidar_verified_pct": val_results.get("lidar_verified_pct",   0),
                "epoch":                  epoch + 1,
                **{f"hw/{k}": v for k, v in telemetry.items()},
            }
            for k, v in log_payload.items():
                writer.add_scalar(k, v, epoch)
            _log_metrics(mlflow_run, wandb_run, log_payload, epoch)

            # Periodic checkpoint
            if (epoch + 1) % ckpt_interval == 0:
                ckpt_path = weight_dir / f"{run_name}_epoch{epoch+1:03d}.pt"
                m = model.module if hasattr(model, "module") else model
                _save_checkpoint(ckpt_path, {
                    "epoch":     epoch,
                    "model":     m.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cfg":       cfg,
                    "best_map":  best_map,
                    "val":       val_results,
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda":  torch.cuda.get_rng_state_all(),
                    "rng_numpy": np.random.get_state(),
                    "rng_python": random.getstate(),
                })

            # Best model
            if current_map > best_map:
                best_map = current_map
                best_ckpt_path = weight_dir / f"{run_name}_best.pt"
                m = model.module if hasattr(model, "module") else model
                _save_checkpoint(best_ckpt_path, {
                    "epoch":     epoch,
                    "model":     m.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cfg":       cfg,
                    "best_map":  best_map,
                    "val":       val_results,
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda":  torch.cuda.get_rng_state_all(),
                    "rng_numpy": np.random.get_state(),
                    "rng_python": random.getstate(),
                })

        # Early stopping (all ranks check)
        if stopper.step(current_map):
            if is_main():
                log.info(
                    f"[EARLY STOP] No mAP improvement for {stopper.patience} epochs "
                    f"(best={stopper.best:.4f}) — stopping at epoch {epoch+1}"
                )
                if mlflow_run:
                    mlflow_run.log_param("stopped_epoch", epoch + 1)
                if wandb_run:
                    wandb_run.summary["stopped_epoch"] = epoch + 1
            break

    # ---- Save final foundation weights + verify integrity --------------------
    if is_main():
        final_name = cfg["output"]["naming"].format(model=ARCH, level=args.level)
        final_path = weight_dir / final_name
        m = model.module if hasattr(model, "module") else model

        if hasattr(m, "save_weights"):
            m.save_weights(final_path)
            final_path.with_suffix(".sha256").write_text(_sha256(final_path))
        else:
            _save_checkpoint(final_path, {
                "epoch": epoch, "model": m.state_dict(),
                "cfg": cfg, "best_map": best_map,
            })

        # Integrity verification before FC Reinit handover
        ok = _verify_checkpoint(final_path)
        if not ok:
            log.error(f"INTEGRITY CHECK FAILED for {final_path} — do NOT pass to FC Reinit")
        else:
            log.info(f"Foundation weights verified and ready for FC Reinit: {final_path}")

        if mlflow_run:
            try:
                mlflow_run.log_artifact(str(final_path))
                mlflow_run.end_run()
            except Exception:
                pass

        if wandb_run:
            try:
                wandb_run.finish()
            except Exception:
                pass

        writer.close()
        log.info(f"[DONE] {run_name} — best mAP50_95={best_map:.4f}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
