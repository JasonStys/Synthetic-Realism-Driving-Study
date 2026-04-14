# -*- coding: utf-8 -*-
"""
btl_stage1_yolov8.py — BTL Phase 1: Synthetic Foundation Training (YOLOv8 Head).

Architecture-specific execution head extracted from btl_stage1_foundation.py.
Hard-locked to YOLOv8m; all BTL++ protocol hyperparameters are immutable.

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
  python phase1_model_training/train/btl_stage1_yolov8.py \\
      --level L2 --workspace .

  # Dual GPU (A5500 production)
  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_yolov8.py \\
      --level L2 --workspace .

Outputs
-------
  phase1_model_training/outputs/weights/yolov8_{level}_foundation.pt
  phase1_model_training/outputs/runs/yolov8_{level}/  (TensorBoard)
  phase1_model_training/outputs/eval_reports/yolov8_{level}_summary.json
  phase1_model_training/outputs/eval_reports/yolov8_{level}_per_image.json
  mlflow/                                              (local MLflow store)
  W&B dashboard                                        (wandb.ai)

  Regenerate JSON only (no training), from repo root with GPU:
    python phase1_model_training/train/btl_stage1_yolov8.py --level L1 --workspace . \\
      --eval-export-only --weights phase1_model_training/outputs/weights/yolov8_L1_best.pt

Scientific SSOT
---------------
  Do NOT modify protocol constants defined in this file without updating
  phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md and the SSOT
  btl_stage1_foundation.py simultaneously.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import webdataset as wds
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from augment import DetectionAugment, mixup_batch
from dataset import _collate, _decode_sample, make_loader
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
ARCH              = "yolov8"        # hard-locked architecture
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
BTL_EVAL_DUMP_BATCHES = 100         # per-image JSON export (first N val-style batches, main only)


# ---------------------------------------------------------------------------
# Observability helpers
# ---------------------------------------------------------------------------

def _mlflow_run_id_path(workspace: Path, run_name: str) -> Path:
    return workspace / "mlflow" / f"{run_name}.run_id"


def _init_mlflow(cfg: dict, run_name: str, workspace: Path, is_resume: bool = False):
    """
    Initialize or resume an MLflow run.

    On fresh start: logs all immutable protocol parameters.
    On resume (is_resume=True): only resumes the existing run — params are
    immutable in MLflow; re-logging them raises MlflowException.
    """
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

        if not is_resume:
            # Params are immutable — only log on a fresh run, never on resume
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
            log.info("MLflow initialized (fresh run)")
        else:
            log.info(f"MLflow resumed (run_id={mlflow.active_run().info.run_id})")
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
                "arch":            ARCH,
                "lr":              cfg["training"]["lr"],
                "weight_decay":    BTL_WEIGHT_DECAY,
                "momentum":        BTL_MOMENTUM,
                "nesterov":        BTL_NESTEROV,
                "batch_size":      BTL_BASE_BATCH,
                "grad_accum":      BTL_GRAD_ACCUM,
                "virtual_batch":   BTL_VIRTUAL_BATCH,
                "mixup_alpha":     BTL_MIXUP_ALPHA,
                "epochs":          BTL_EPOCHS,
                "image_size":      cfg["data"]["image_size"],
                "amp":             BTL_AMP,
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


def _split_shards(
    tar_paths: list[str],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """
    Deterministic 90/10 train/val shard split by fixed seed.

    Shards are canonically sorted then shuffled once by seed — the split is
    stable across runs and independent of the streaming shuffle buffer.
    HF streaming pipe: paths are returned unchanged for both splits.

    Returns:
        (train_shards, val_shards)
    """
    local = [p for p in tar_paths if not p.startswith("pipe:")]
    if not local:
        return tar_paths, tar_paths   # streaming fallback: no deterministic split possible
    rng = random.Random(seed)
    shuffled = sorted(local)          # canonical sort first → reproducible baseline
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_fraction))
    return shuffled[n_val:], shuffled[:n_val]   # train, val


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
# Training step (YOLOv8-specific — DINO multi-crop path removed)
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

    L3 dual-metric mode (lidar_projector is not None):
      mAP50_95_rgb_raw        — pure RGB detections, no score adjustment
      mAP50_95_lidar_penalized — after LiDAR sensor redundancy penalty
                                 (Safety Robustness Reliability Floor per BTL++ protocol)
      lidar_verified_pct      — fraction of detections clearing T>=5 LiDAR point threshold

    L1/L2: single-metric pass; dual keys are absent from the returned dict.
    """
    model.eval()
    metrics.reset()
    lidar_stats_accum: list[dict] = []

    # L3 dual-metric: second BTLMetrics instance accumulates pre-LiDAR (RGB-raw) scores
    rgb_metrics: Optional[BTLMetrics] = BTLMetrics(device) if lidar_projector is not None else None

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

            # L3: LiDAR sensor redundancy filter — dual metric path
            if lidar_projector is not None and preds:
                lidar_batch = batch.get("lidar", [None] * len(preds))
                calib_batch = batch.get("meta",  [{}]   * len(preds))
                pred_boxes  = [p["boxes"]  for p in preds]
                pred_scores = [p["scores"] for p in preds]

                # Snapshot RGB-raw scores before in-place LiDAR overwrite
                preds_rgb = [
                    {"boxes": p["boxes"], "scores": p["scores"].clone(), "labels": p["labels"]}
                    for p in preds
                ]

                verified = verify_detections_batch(
                    lidar_projector, lidar_batch, calib_batch,
                    pred_boxes, pred_scores, img_w=img_w, img_h=img_h,
                )
                for j, v in enumerate(verified):
                    preds[j]["scores"] = v["scores"]   # LiDAR-penalized scores in-place
                lidar_stats_accum.extend(verified)

                rgb_metrics.update(preds_rgb, tgts)    # RGB-raw pass (pre-LiDAR)

            if preds:
                metrics.update(preds, tgts)

    # Compute LiDAR-penalized (or plain L1/L2) metrics
    result = metrics.compute()

    if lidar_stats_accum:
        result.update(lidar_verification_stats(lidar_stats_accum))

    # L3: merge dual metric keys for scientific comparability
    if rgb_metrics is not None:
        rgb_result = rgb_metrics.compute()
        result["mAP50_95_rgb_raw"]         = rgb_result.get("mAP50_95", float("nan"))
        result["mAP50_95_lidar_penalized"]  = result.get("mAP50_95",    float("nan"))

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


def _decode_sample_with_key(sample: dict, target_size: tuple[int, int], level: str) -> dict:
    out = _decode_sample(sample, target_size, level)
    meta = dict(out["meta"])
    meta["shard_sample_key"] = sample.get("__key__", "")
    out["meta"] = meta
    return out


def make_eval_dump_loader(
    tar_paths: list[str],
    target_size: tuple[int, int],
    level: str,
    batch_size: int,
    num_workers: int = 2,
) -> DataLoader:
    """All shards on one process (no DDP split) for eval export."""
    ds = wds.WebDataset(tar_paths, nodesplitter=None, shardshuffle=False).map(
        lambda s: _decode_sample_with_key(s, target_size, level)
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=True,
        drop_last=False,
    )


def _resolve_weight_path(workspace: Path, path_str: str) -> Path:
    """Resolve --weights: try cwd, then workspace-relative (common when launching from train/)."""
    p = Path(path_str).expanduser()
    if p.is_file():
        return p.resolve()
    candidates = [
        (workspace / path_str).resolve(),
        p.resolve(),
        (Path.cwd() / path_str).resolve(),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return p.resolve()


def _load_yolo_weights(m: nn.Module, path: Path, device: torch.device) -> None:
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        m.load_state_dict(raw["model"])
    else:
        m.model.load_state_dict(raw)
    m.to(device)


def _write_run_summary_json(
    path: Path,
    *,
    run_name: str,
    arch: str,
    level: str,
    stopped_epoch_1based: int,
    best_map50_95: float,
    foundation_path: Path,
    best_ckpt_path: Path,
    cfg: dict,
    last_val: dict[str, Any],
    best_val: dict[str, Any],
    early_stopped: bool,
) -> None:
    import math as _math
    from metrics import PEDESTRIAN_PIVOT

    # Recompute pedestrian_pivot_ok from stored F1 to ensure consistency
    # even when loading from a checkpoint produced by an older code version.
    best_val = dict(best_val)  # shallow copy — do not mutate caller's dict
    ped_f1 = float(best_val.get("F1_pedestrian", 0.0))
    if not _math.isfinite(ped_f1) or ped_f1 < 0:
        ped_f1 = 0.0
    best_val["pedestrian_pivot_ok"] = float(ped_f1 >= PEDESTRIAN_PIVOT)

    payload = {
        "run_name": run_name,
        "arch": arch,
        "level": level,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stopped_epoch": stopped_epoch_1based,
        "early_stopped": early_stopped,
        "best_mAP50_95": best_map50_95,
        "summary_metrics_at_best_checkpoint": best_val,
        "summary_metrics_last_validation_epoch": last_val,
        "artifacts": {
            "foundation_weights": str(foundation_path.resolve()),
            "best_checkpoint": str(best_ckpt_path.resolve()) if best_ckpt_path.is_file() else None,
        },
        "protocol": {
            "epochs_planned": BTL_EPOCHS,
            "warmup_epochs": BTL_WARMUP_EPOCHS,
            "early_stop_patience": BTL_EARLY_STOP,
            "mixup_alpha": BTL_MIXUP_ALPHA,
            "virtual_batch": BTL_VIRTUAL_BATCH,
            "image_size": list(cfg.get("data", {}).get("image_size", [])),
            "cohort": (cfg.get("data", {}).get("cohorts", {}).get(level) or {}).get("name"),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    log.info(f"Wrote run summary JSON -> {path}")


def _dump_per_image_eval_json(
    model: nn.Module,
    tar_paths: list[str],
    target_size: tuple[int, int],
    level: str,
    device: torch.device,
    out_path: Path,
    max_batches: int,
) -> None:
    """Image-level preds vs GT for partner handoff (JSON array under key 'per_image')."""
    loader = make_eval_dump_loader(
        tar_paths, target_size, level, batch_size=BTL_BASE_BATCH, num_workers=2
    )
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            boxes = batch["boxes"]
            labels = batch["labels"]
            metas = batch["meta"]
            with autocast(enabled=BTL_AMP):
                preds = _yolo_val_preds_nms(model, images, device)
            B = images.shape[0]
            for i in range(B):
                pr = preds[i] if i < len(preds) else {}
                bx = boxes[i] if i < len(boxes) else torch.zeros(0, 4)
                lb = labels[i] if i < len(labels) else torch.zeros(0, dtype=torch.long)
                rows.append({
                    "batch_idx": b_idx,
                    "in_batch_idx": i,
                    "meta": metas[i] if i < len(metas) else {},
                    "gt_boxes_xyxy": bx.detach().cpu().tolist(),
                    "gt_labels": lb.detach().cpu().tolist(),
                    "pred_boxes_xyxy": pr.get("boxes", torch.zeros(0, 4)).detach().cpu().tolist(),
                    "pred_scores": pr.get("scores", torch.zeros(0)).detach().cpu().tolist(),
                    "pred_labels": pr.get("labels", torch.zeros(0, dtype=torch.long)).detach().cpu().tolist(),
                })
    out = {
        "run_note": "Per-image predictions vs GT; subset = first max_batches from full-shard stream (export loader).",
        "max_batches": max_batches,
        "batch_size": BTL_BASE_BATCH,
        "per_image": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    log.info(f"Wrote per-image eval JSON -> {out_path} ({len(rows)} images)")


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

    def step(self, metric: float, epoch_0based: int, warmup_epochs: int) -> bool:
        """
        Patience advances only after warmup and only for finite mAP50_95 >= 0.
        Invalid metrics (NaN, corrupt -1) do not consume patience.
        """
        if epoch_0based < warmup_epochs:
            return False
        if not math.isfinite(metric) or metric < 0:
            return False
        if metric > self.best + self.min_delta:
            self.best = metric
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
        description="BTL Stage 1 Foundation Training — YOLOv8 Execution Head"
    )
    # --arch is fixed; accepted as a passthrough for torchrun compatibility
    ap.add_argument("--arch",     default=ARCH, choices=[ARCH],
                    help=f"Architecture (hard-locked to {ARCH})")
    ap.add_argument("--level",    required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--resume",   default=None, type=str)
    ap.add_argument("--no-wandb", action="store_true", help="disable W&B logging")
    ap.add_argument(
        "--eval-export-only",
        action="store_true",
        help="Load --weights and write summary + per-image JSON under outputs/eval_reports/ (no training).",
    )
    ap.add_argument(
        "--weights",
        default=None,
        type=str,
        help="Foundation .pt or checkpoint .pt for --eval-export-only.",
    )
    ap.add_argument(
        "--eval-dump-batches",
        type=int,
        default=BTL_EVAL_DUMP_BATCHES,
        help="Max batches for per-image JSON export.",
    )
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    cfg       = load_protocol(workspace)

    if args.eval_export_only:
        if not args.weights:
            log.error("--eval-export-only requires --weights <path/to.pt>")
            return
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        cohort = cfg["data"]["cohorts"][args.level]
        tar_paths = find_local_tars(workspace, cohort["name"])
        if not tar_paths:
            log.error("No local TAR shards found; cannot run per-image export.")
            return
        H, W = cfg["data"]["image_size"]
        wpath = _resolve_weight_path(workspace, args.weights)
        if not wpath.is_file():
            log.error(f"Weights not found: {args.weights!r} (tried workspace-relative under {workspace})")
            return
        m = build_model(ARCH, pretrained=False)
        _load_yolo_weights(m, wpath, device)
        _run_tag_eval = os.environ.get("BTL_RUN_TAG", "").strip()
        eval_dir = workspace / "phase1_model_training" / "outputs" / (
            f"eval_reports/{_run_tag_eval}" if _run_tag_eval else "eval_reports"
        )
        run_name = f"{ARCH}_{args.level}"
        raw_ck: dict = {}
        try:
            loaded = torch.load(wpath, map_location="cpu", weights_only=False)
            raw_ck = loaded if isinstance(loaded, dict) else {}
        except Exception:
            pass
        best_val = raw_ck.get("val", {}) if raw_ck else {}
        ep = raw_ck.get("epoch", -1)
        stopped = int(ep) + 1 if isinstance(ep, int) and ep >= 0 else 0
        bm = float(
            raw_ck.get("best_map", best_val.get("mAP50_95", 0.0))
            if raw_ck
            else best_val.get("mAP50_95", 0.0)
        )
        _write_run_summary_json(
            eval_dir / f"{run_name}_summary.json",
            run_name=run_name,
            arch=ARCH,
            level=args.level,
            stopped_epoch_1based=stopped,
            best_map50_95=bm,
            foundation_path=wpath,
            best_ckpt_path=wpath,
            cfg=cfg,
            last_val=best_val,
            best_val=best_val,
            early_stopped=False,
        )
        try:
            _dump_per_image_eval_json(
                m,
                tar_paths,
                (H, W),
                args.level,
                device,
                eval_dir / f"{run_name}_per_image.json",
                max_batches=args.eval_dump_batches,
            )
        except Exception as e:
            log.warning(f"Per-image export failed: {e}")
        log.info("[DONE] eval-export-only")
        return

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
        log.info(f"BTL Stage 1 [YOLOv8]  |  {run_name}  |  GPUs={world_size}  |  device={device}")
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
        mlflow_run = _init_mlflow(cfg, run_name, workspace, is_resume=bool(args.resume))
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

    # Deterministic 90/10 train/val shard split — fixed seed, not streaming shuffle
    train_shards, val_shards = _split_shards(
        tar_paths, val_fraction=0.1, seed=cfg["experiment"]["seed"]
    )
    if is_main():
        log.info(
            f"Shard split (seed={cfg['experiment']['seed']}): "
            f"{len(train_shards)} train / {len(val_shards)} val "
            f"(total={len(tar_paths)})"
        )

    train_loader = make_loader(
        train_shards,
        target_size=(H, W),
        level=args.level,
        batch_size=BTL_BASE_BATCH,
        num_workers=4,
    )
    val_loader = make_loader(
        val_shards,
        target_size=(H, W),
        level=args.level,
        batch_size=BTL_BASE_BATCH,
        num_workers=2,
    )

    # Model — YOLOv8m, pretrained backbone, all parameters trainable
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

    # BTL_RUN_TAG (e.g. "v1.0.3") creates a versioned subdirectory under
    # outputs/weights/ and outputs/eval_reports/ to prevent path collisions
    # between parallel Slurm batches targeting the same architecture+level.
    _run_tag = os.environ.get("BTL_RUN_TAG", "").strip()
    _tag_suffix = f"/{_run_tag}" if _run_tag else ""
    weight_dir = workspace / (cfg["output"]["weights_dir"] + _tag_suffix)
    if is_main():
        weight_dir.mkdir(parents=True, exist_ok=True)

    # Resume (load into unwrapped module — checkpoints save m.state_dict() pre-DDP).
    # Entire checkpoint on CPU: map_location=cuda breaks torch.set_rng_state (needs CPU ByteTensor).
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        _raw = model.module if hasattr(model, "module") else model
        _raw.load_state_dict(ckpt["model"])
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
    last_val_results: dict[str, Any] = {}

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
        last_val_results = val_results

        if is_main():
            # L3: append dual-metric suffix when keys are present
            _dual_str = (
                f" | rgb={val_results['mAP50_95_rgb_raw']:.3f}"
                f" pen={val_results['mAP50_95_lidar_penalized']:.3f}"
                if "mAP50_95_rgb_raw" in val_results else ""
            )
            log.info(
                f"[{run_name}] epoch {epoch+1:03d}/{BTL_EPOCHS} | "
                f"loss={epoch_loss:.4f} | mAP50={val_results['mAP50']:.3f} | "
                f"mAP50_95={current_map:.3f}{_dual_str} | "
                f"F1_ped={val_results.get('F1_pedestrian', 0):.3f} | "
                f"{elapsed:.1f}s"
            )

            telemetry = _gpu_telemetry()

            log_payload = {
                "train/loss":                   epoch_loss,
                "train/lr":                     scheduler.get_last_lr()[0],
                "val/mAP50":                    val_results["mAP50"],
                "val/mAP50_95":                 current_map,
                "val/AP50_car":                 val_results.get("AP50_car",                 0),
                "val/AP50_ped":                 val_results.get("AP50_pedestrian",           0),
                "val/AP50_truck":               val_results.get("AP50_truck",               0),
                "val/F1_car":                   val_results.get("F1_car",                   0),
                "val/F1_ped":                   val_results.get("F1_pedestrian",             0),
                "val/F1_truck":                 val_results.get("F1_truck",                 0),
                "val/ped_pivot_ok":             val_results.get("pedestrian_pivot_ok",       0),
                "val/lidar_verified_pct":       val_results.get("lidar_verified_pct",        0),
                # L3 dual-metric (non-zero only for level=L3; guarded by is_main())
                "val/mAP50_95_rgb_raw":         val_results.get("mAP50_95_rgb_raw",         0),
                "val/mAP50_95_lidar_penalized": val_results.get("mAP50_95_lidar_penalized", 0),
                "epoch":                        epoch + 1,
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

        # Early stopping (all ranks check); skip patience during warmup / invalid mAP
        if stopper.step(current_map, epoch, BTL_WARMUP_EPOCHS):
            if is_main():
                log.info(
                    f"[EARLY STOP] No mAP improvement for {stopper.patience} epochs "
                    f"(best={stopper.best:.4f}) — stopping at epoch {epoch+1}"
                )
                if mlflow_run:
                    try:
                        # Params are immutable in MLflow; resume reuses run_id and may
                        # have logged stopped_epoch in a prior segment — use tags.
                        mlflow_run.set_tag(
                            "stopped_epoch", str(epoch + 1)
                        )
                    except Exception as e:
                        log.warning(f"MLflow stopped_epoch tag failed (non-fatal): {e}")
                if wandb_run:
                    wandb_run.summary["stopped_epoch"] = epoch + 1
            break

    if world_size > 1:
        dist.barrier()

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

        eval_dir = workspace / "phase1_model_training" / "outputs" / (
            f"eval_reports/{_run_tag}" if _run_tag else "eval_reports"
        )
        eval_dir.mkdir(parents=True, exist_ok=True)
        best_pt = weight_dir / f"{run_name}_best.pt"
        best_val_metrics: dict[str, Any] = {}
        if best_pt.is_file():
            bck = torch.load(best_pt, map_location="cpu", weights_only=False)
            best_val_metrics = dict(bck.get("val", {}) or {})
        _write_run_summary_json(
            eval_dir / f"{run_name}_summary.json",
            run_name=run_name,
            arch=ARCH,
            level=args.level,
            stopped_epoch_1based=epoch + 1,
            best_map50_95=float(max(best_map, stopper.best)),
            foundation_path=final_path,
            best_ckpt_path=best_pt,
            cfg=cfg,
            last_val=last_val_results,
            best_val=best_val_metrics,
            early_stopped=stopper.triggered,
        )
        m_eval = model.module if hasattr(model, "module") else model
        try:
            _dump_per_image_eval_json(
                m_eval,
                tar_paths,
                (H, W),
                args.level,
                device,
                eval_dir / f"{run_name}_per_image.json",
                max_batches=args.eval_dump_batches,
            )
        except Exception as e:
            log.warning(f"Per-image eval export failed (non-fatal): {e}")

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
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
