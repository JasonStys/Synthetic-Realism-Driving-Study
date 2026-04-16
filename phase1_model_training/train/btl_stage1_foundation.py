# -*- coding: utf-8 -*-
"""
btl_stage1_foundation.py — BTL Phase 1: Synthetic Foundation Training Engine.

Executes 100-epoch pre-training for one architecture + cohort pair.
Designed for Dual RTX A5500 (2x24GB); tested on single RTX 4080 (16GB).

Features
--------
  DDP + AMP            : DistributedDataParallel + GradScaler for both GPUs
  Gradient accumulation: virtual batch >= 64 always maintained
  Gradient clipping    : max_norm=10 prevents divergence
  Dual observability   : MLflow (local artifacts) + W&B (live visualization)
  Hardware telemetry   : GPU temp + VRAM logged every epoch
  Early stopping       : halts if val mAP does not improve for 15 epochs
  Level physics        : L1=linear, L2=Drago(b=0.85), L3=raw+LiDAR
  NaN watchdog         : aborts and saves emergency checkpoint on loss=NaN
  Checkpoint integrity : SHA-256 hash verified before handover to FC Reinit
  Resume               : --resume <checkpoint.pt> restarts from any epoch

Usage
-----
  # Single GPU (4080 test)
  python phase1_model_training/train/btl_stage1_foundation.py \\
      --arch yolov8 --level L2 --workspace .

  # Dual GPU (A5500 production)
  torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_foundation.py \\
      --arch yolov8 --level L2 --workspace .

Outputs
-------
  phase1_model_training/outputs/weights/{arch}_{level}_foundation.pt
  phase1_model_training/outputs/runs/{arch}_{level}/  (TensorBoard)
  mlflow/                                              (local MLflow store)
  W&B dashboard                                        (wandb.ai)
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


# ---------------------------------------------------------------------------
# Observability helpers
# ---------------------------------------------------------------------------

def _mlflow_run_id_path(workspace: Path, run_name: str) -> Path:
    """Persist MLflow run_id so resumed training continues the same experiment."""
    return workspace / "mlflow" / f"{run_name}.run_id"


def _init_mlflow(cfg: dict, run_name: str, workspace: Path):
    try:
        import mlflow
        log_cfg = cfg.get("logging") or {}
        custom_uri = log_cfg.get("mlflow_tracking_uri")
        mlflow_dir = workspace / "mlflow"
        mlflow_dir.mkdir(parents=True, exist_ok=True)
        if custom_uri:
            mlflow.set_tracking_uri(custom_uri)
        else:
            mlflow.set_tracking_uri(f"file://{mlflow_dir.resolve()}")
        mlflow.set_experiment(cfg["experiment"]["name"])

        # Resume existing run if run_id sidecar exists
        run_id_path = _mlflow_run_id_path(workspace, run_name)
        existing_run_id = run_id_path.read_text().strip() if run_id_path.is_file() else None
        mlflow.start_run(run_name=run_name, run_id=existing_run_id)

        # Persist run_id for future resumes
        run_id_path.write_text(mlflow.active_run().info.run_id)
        mlflow.log_params({
            "arch":             run_name.split("_")[0],
            "level":            run_name.split("_")[1],
            "epochs":           cfg["experiment"]["epochs"],
            "lr":               cfg["training"]["lr"],
            "weight_decay":     cfg["training"]["weight_decay"],
            "batch_size":       cfg["training"]["base_batch_size"],
            "grad_accum":       cfg["training"]["grad_accum_steps"],
            "mixup_alpha":      cfg["augmentation"]["mixup_alpha"],
            "amp":              cfg["training"]["amp"],
            "image_size":       str(cfg["data"]["image_size"]),
            "early_stop_patience": cfg["training"]["early_stop_patience"],
        })
        log.info("MLflow initialized")
        return mlflow
    except Exception as e:
        log.warning(f"MLflow init failed (non-fatal): {e}")
        return None


def _init_wandb(cfg: dict, run_name: str, arch: str, level: str):
    """
    Partition runs in the W&B UI by foundation level (group) and architecture
    (job_type + tags) to avoid cross-level collisions in ROI / matrix views.
    """
    try:
        import wandb
        log_cfg = cfg.get("logging") or {}
        project = log_cfg.get("wandb_project") or cfg["experiment"]["name"]
        wandb.init(
            project=project,
            name=run_name,
            group=f"Foundation-{level}",
            job_type=arch,
            tags=[arch, level, "stage1_foundation"],
            config={
                "architecture":     arch,
                "foundation_level": level,
                "lr":               cfg["training"]["lr"],
                "weight_decay":     cfg["training"]["weight_decay"],
                "batch_size":       cfg["training"]["base_batch_size"],
                "grad_accum":       cfg["training"]["grad_accum_steps"],
                "mixup_alpha":      cfg["augmentation"]["mixup_alpha"],
                "epochs":           cfg["experiment"]["epochs"],
                "image_size":       cfg["data"]["image_size"],
                "amp":              cfg["training"]["amp"],
            },
            resume="allow",
        )
        log.info("W&B initialized")
        return wandb
    except Exception as e:
        log.warning(f"W&B init failed (non-fatal): {e}")
        return None


def _persist_wandb_run_link(workspace: Path, run_name: str, wandb_mod) -> None:
    """Write run id + URL for Streamlit / ops (local JSON sidecar)."""
    try:
        run = wandb_mod.run
        if run is None:
            return
        out_dir = workspace / "phase1_model_training" / "outputs" / "wandb_run_ids"
        out_dir.mkdir(parents=True, exist_ok=True)
        url = getattr(run, "url", None)
        payload = {"run_name": run_name, "run_id": run.id, "run_url": url}
        (out_dir / f"{run_name}.json").write_text(json.dumps(payload, indent=2))
        log.info(f"W&B run link -> {out_dir / (run_name + '.json')}")
    except Exception as e:
        log.warning(f"W&B sidecar write failed (non-fatal): {e}")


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
    """Read GPU temperature and VRAM for all visible GPUs."""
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
    """Find local TAR shards for a cohort."""
    base = workspace / "Datasets" / "cache" / "btl" / "phase0_final" / cohort_name
    shards = sorted(base.glob("*.tar"))
    return [str(s) for s in shards]


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def train_step(
    model:          nn.Module,
    batch:          dict,
    optimizer:      torch.optim.Optimizer,
    scaler:         GradScaler,
    augmentor:      DetectionAugment,
    cfg:            dict,
    step:           int,
    device:         torch.device,
    dino_multicrop: Optional[DINOMultiCrop] = None,
) -> float:
    images = batch["images"].to(device, non_blocking=True)
    boxes  = [b.to(device) for b in batch["boxes"]]
    labels = [l.to(device) for l in batch["labels"]]

    # DINO multi-crop: replace each image with its global crop for the main
    # forward pass; local crops are used for the self-distillation loss.
    # For non-DINO architectures this is a no-op.
    if dino_multicrop is not None:
        import torchvision.transforms.functional as TF2
        from PIL import Image as PILImage
        global_images = []
        for img_t in images:
            # Convert tensor back to PIL for DINOMultiCrop transforms
            pil = PILImage.fromarray(
                (img_t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype("uint8")
            )
            crops = dino_multicrop(pil)  # [global, local_1, ..., local_n]
            global_images.append(crops[0].to(device))
            # local crops are used in DINO self-distillation (future: teacher-student)
        images = torch.stack(global_images)

    for i in range(len(images)):
        images[i], boxes[i] = augmentor(images[i], boxes[i])

    if cfg["augmentation"]["mixup_alpha"] > 0:
        images, boxes, labels, _ = mixup_batch(
            images, boxes, labels, alpha=cfg["augmentation"]["mixup_alpha"]
        )

    grad_accum = cfg["training"]["grad_accum_steps"]
    targets = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

    with autocast(enabled=cfg["training"]["amp"]):
        loss_dict = model(images, targets)
        if isinstance(loss_dict, dict):
            loss = sum(loss_dict.values()) / grad_accum
        else:
            loss = loss_dict / grad_accum

    scaler.scale(loss).backward()

    if (step + 1) % grad_accum == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return float(loss) * grad_accum


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------

def run_validation(
    model:            nn.Module,
    loader,
    metrics:          BTLMetrics,
    device:           torch.device,
    cfg:              dict,
    max_batches:      int = 50,
    lidar_projector:  Optional[LiDARProjector] = None,
    img_w:            int = 1024,
    img_h:            int = 768,
) -> dict[str, float]:
    """
    Run validation on up to max_batches batches, return metric dict.
    If lidar_projector is provided (L3 only), applies sensor redundancy filter
    and logs LiDAR verification statistics alongside mAP.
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

            with autocast(enabled=cfg["training"]["amp"]):
                outputs = model(images)

            preds = _normalize_predictions(outputs, device)
            tgts  = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]

            # L3: apply LiDAR sensor redundancy filter
            if lidar_projector is not None and preds:
                lidar_batch = batch.get("lidar", [None] * len(preds))
                calib_batch = batch.get("meta",  [{}]   * len(preds))
                pred_boxes  = [p["boxes"]  for p in preds]
                pred_scores = [p["scores"] for p in preds]
                verified    = verify_detections_batch(
                    lidar_projector, lidar_batch, calib_batch,
                    pred_boxes, pred_scores, img_w=img_w, img_h=img_h,
                )
                # Replace scores with LiDAR-verified scores
                for j, v in enumerate(verified):
                    preds[j]["scores"] = v["scores"]
                lidar_stats_accum.extend(verified)

            if preds:
                metrics.update(preds, tgts)

    result = metrics.compute()

    # Append LiDAR verification stats if available
    if lidar_stats_accum:
        result.update(lidar_verification_stats(lidar_stats_accum))

    return result


def _normalize_predictions(outputs, device) -> list[dict]:
    """Convert model-specific output format to torchmetrics list-of-dicts."""
    if outputs is None:
        return []
    # Ultralytics YOLO: list of Results objects
    if hasattr(outputs, "__iter__") and hasattr(outputs, "__len__"):
        preds = []
        for o in outputs:
            if hasattr(o, "boxes") and o.boxes is not None:
                b = o.boxes
                preds.append({
                    "boxes":  b.xyxy.to(device) if hasattr(b, "xyxy") else torch.zeros((0,4), device=device),
                    "scores": b.conf.to(device)  if hasattr(b, "conf") else torch.zeros(0, device=device),
                    "labels": b.cls.long().to(device) if hasattr(b, "cls") else torch.zeros(0, dtype=torch.long, device=device),
                })
        return preds
    # Faster R-CNN: already list of dicts
    if isinstance(outputs, (list, tuple)) and len(outputs) > 0 and isinstance(outputs[0], dict):
        return [{
            "boxes":  o.get("boxes",  torch.zeros((0,4), device=device)),
            "scores": o.get("scores", torch.zeros(0, device=device)),
            "labels": o.get("labels", torch.zeros(0, dtype=torch.long, device=device)),
        } for o in outputs]
    return []


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best       = -float("inf")
        self.counter    = 0
        self.triggered  = False

    def step(self, metric: float, epoch_0based: int, warmup_epochs: int) -> bool:
        """Returns True if training should stop; patience skips warmup and invalid mAP."""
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
    ap = argparse.ArgumentParser(description="BTL Stage 1 Foundation Training")
    ap.add_argument("--arch",      required=True, choices=["yolov8","yolov10","faster_rcnn","dino"])
    ap.add_argument("--level",     required=True, choices=["L1","L2","L3"])
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--resume",    default=None, type=str)
    ap.add_argument("--no-wandb",  action="store_true", help="disable W&B logging")
    ap.add_argument("--coco-override", default=None, type=str,
                    help="Path to a COCO JSON manifest that replaces the protocol.yaml cohort "
                         "for this run (Variant E: joint L3+L4). Image root is inferred as the "
                         "parent directory of the JSON, or set via --coco-image-root.")
    ap.add_argument("--coco-image-root", default=None, type=str,
                    help="Image root directory when --coco-override is set.")
    ap.add_argument("--run-tag", default=None, type=str,
                    help="Override output subdirectory tag (e.g. v3.0.0 for Variant E).")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    cfg       = load_protocol(workspace)

    # DDP init
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK",       0))
    world_size = int(os.environ.get("WORLD_SIZE",  1))
    if world_size > 1:
        dist.init_process_group(backend=cfg["hardware"]["backend"])
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    set_seed(cfg["experiment"]["seed"] + rank)

    run_name  = f"{args.arch}_{args.level}"
    epochs    = cfg["experiment"]["epochs"]
    cohort    = cfg["data"]["cohorts"][args.level]

    if is_main():
        log.info(f"{'='*64}")
        log.info(f"BTL Stage 1  |  {run_name}  |  GPUs={world_size}  |  device={device}")
        log.info(f"Level physics: L1=linear | L2=Drago(b=0.85) | L3=raw+LiDAR")
        log.info(f"{'='*64}")

    # Observability (main process only)
    mlflow_run = None
    wandb_run  = None
    writer     = None
    if is_main():
        mlflow_run = _init_mlflow(cfg, run_name, workspace)
        if not args.no_wandb:
            wandb_run = _init_wandb(cfg, run_name, args.arch, args.level)
            if wandb_run:
                _persist_wandb_run_link(workspace, run_name, wandb_run)
        runs_dir = workspace / cfg["output"]["runs_dir"] / run_name
        runs_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(runs_dir)
        log.info(
            f"[LOGGING_HEARTBEAT] MLflow={'CONNECTED' if mlflow_run else 'OFF'} | "
            f"W&B={'CONNECTED' if wandb_run else 'OFF'} | "
            f"mixup_alpha={cfg['augmentation']['mixup_alpha']} | "
            f"epochs={epochs} (protocol lock)"
        )

    H, W = cfg["data"]["image_size"]

    if args.coco_override:
        # Variant E (or any custom cohort): load from COCO JSON + image directory
        # instead of WebDataset TARs.  Uses the same RealValDataset pattern as
        # the forensic evaluator, but wrapped in a training DataLoader with shuffle.
        import json as _json
        from collections import defaultdict as _defaultdict
        from PIL import Image as _PILImage
        import torchvision.transforms.functional as _TF

        _IMG_MEAN = [0.485, 0.456, 0.406]
        _IMG_STD  = [0.229, 0.224, 0.225]

        class _CocoTrainDataset(torch.utils.data.Dataset):
            def __init__(self, coco_json: Path, image_root: Path):
                with open(coco_json) as fh:
                    coco = _json.load(fh)
                self.image_root = image_root
                self.images = coco["images"]
                # BTL class id mapping: {coco_category_id: 0|1|2}
                cat_name_to_idx = {"car": 0, "pedestrian": 1, "truck": 2}
                self.cat_map = {c["id"]: cat_name_to_idx[c["name"]]
                                for c in coco["categories"] if c["name"] in cat_name_to_idx}
                self.ann_map: dict = _defaultdict(list)
                for ann in coco.get("annotations", []):
                    if ann["category_id"] in self.cat_map:
                        self.ann_map[ann["image_id"]].append(ann)
            def __len__(self): return len(self.images)
            def __getitem__(self, idx):
                info = self.images[idx]
                img  = _PILImage.open(self.image_root / info["file_name"]).convert("RGB")
                ow, oh = img.size
                img  = img.resize((W, H), _PILImage.BILINEAR)
                sx, sy = W / ow, H / oh
                img_t = _TF.normalize(
                    torch.from_numpy(__import__("numpy").array(img, dtype=__import__("numpy").float32) / 255.0).permute(2, 0, 1),
                    _IMG_MEAN, _IMG_STD,
                )
                boxes, labels = [], []
                for ann in self.ann_map.get(info["id"], []):
                    x, y, w, h = ann["bbox"]
                    x1, y1 = x * sx, y * sy
                    x2, y2 = (x + w) * sx, (y + h) * sy
                    if x2 - x1 >= 2 and y2 - y1 >= 2:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(self.cat_map[ann["category_id"]])
                return {
                    "image":  img_t,
                    "boxes":  torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
                    "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long),
                }

        def _coco_collate(batch):
            return {
                "images": torch.stack([b["image"]  for b in batch]),
                "boxes":  [b["boxes"]  for b in batch],
                "labels": [b["labels"] for b in batch],
            }

        coco_json  = Path(args.coco_override).resolve()
        img_root   = Path(args.coco_image_root).resolve() if args.coco_image_root else coco_json.parent
        coco_ds    = _CocoTrainDataset(coco_json, img_root)
        if is_main():
            log.info(f"[COCO OVERRIDE] {coco_json}  ({len(coco_ds)} images, root={img_root})")
        bs = cfg["training"]["base_batch_size"]
        train_loader = torch.utils.data.DataLoader(
            coco_ds, batch_size=bs, shuffle=True,  num_workers=4,
            pin_memory=True, drop_last=True, collate_fn=_coco_collate,
        )
        val_loader = torch.utils.data.DataLoader(
            coco_ds, batch_size=bs, shuffle=False, num_workers=2,
            pin_memory=True, drop_last=False, collate_fn=_coco_collate,
        )
    else:
        # Standard WebDataset TAR path
        tar_paths = find_local_tars(workspace, cohort["name"])
        if not tar_paths:
            hf_repo   = "evanpetersen919/synthetic-realism-study"
            tar_paths = [f"pipe:curl -sL https://huggingface.co/datasets/{hf_repo}/resolve/main/{cohort['tar_glob']}"]
            if is_main():
                log.warning(f"No local TARs — streaming from HuggingFace ({hf_repo})")

        train_loader = make_loader(
            tar_paths,
            target_size=(H, W),
            level=args.level,
            batch_size=cfg["training"]["base_batch_size"],
            num_workers=4,
        )
        val_loader = make_loader(
            tar_paths,
            target_size=(H, W),
            level=args.level,
            batch_size=cfg["training"]["base_batch_size"],
            num_workers=2,
            shuffle_buffer=100,
        )

    # Model
    model = build_model(args.arch, pretrained=True).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Linear Scaling Rule: LR scales with effective batch size across GPUs
    # base_lr is calibrated for virtual_batch=64; adjust proportionally
    base_vbatch = 64
    actual_vbatch = cfg["training"]["base_batch_size"] * world_size * cfg["training"]["grad_accum_steps"]
    scaled_lr = cfg["training"]["lr"] * (actual_vbatch / base_vbatch)
    if is_main() and world_size > 1:
        log.info(f"Linear Scaling Rule: LR {cfg['training']['lr']:.5f} -> {scaled_lr:.5f} "
                 f"(vbatch {base_vbatch} -> {actual_vbatch})")

    # Optimizer + scheduler
    # SGD with Nesterov momentum per protocol mandate
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=scaled_lr,
        momentum=cfg["training"]["momentum"],
        nesterov=cfg["training"]["nesterov"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    # Cosine annealing with 10% linear warmup (epoch-stepped)
    warmup_epochs = cfg["training"]["warmup_epochs"]
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs - warmup_epochs, 1),
        eta_min=scaled_lr * 0.01,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_epochs],
    )
    scaler    = GradScaler(enabled=cfg["training"]["amp"])
    augmentor = DetectionAugment()
    stopper   = EarlyStopping(patience=cfg["training"]["early_stop_patience"])

    # DINO multi-crop — instantiated only for DINO architecture
    dino_multicrop = None
    if args.arch == "dino":
        mc_cfg = cfg["augmentation"]["dino_multicrop"]
        dino_multicrop = DINOMultiCrop(
            global_scale=tuple(mc_cfg["global_scale"]),
            local_scale=tuple(mc_cfg["local_scale"]),
            n_local=mc_cfg["local_crops"],
        )
        if is_main():
            log.info(f"DINO multi-crop: 1 global + {mc_cfg['local_crops']} local crops")

    # L3 LiDAR projector
    lidar_projector = LiDARProjector() if args.level == "L3" else None
    metrics   = BTLMetrics(device)
    start_epoch = 0

    # Output dirs — versioned subdir when --run-tag provided (e.g. v3.0.0 for Variant E)
    run_tag = args.run_tag if args.run_tag else ""
    weights_base = workspace / cfg["output"]["weights_dir"]
    weight_dir   = weights_base / run_tag if run_tag else weights_base
    if is_main():
        weight_dir.mkdir(parents=True, exist_ok=True)

    # Resume (load into unwrapped module — checkpoints save m.state_dict() pre-DDP).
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

    ckpt_interval = cfg["logging"]["checkpoint_interval"]
    best_map      = stopper.best
    best_ckpt_path = None

    # ---- Training loop -------------------------------------------------------
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        nan_detected = False

        for step, batch in enumerate(train_loader):
            loss = train_step(
                model, batch, optimizer, scaler, augmentor, cfg, step, device,
                dino_multicrop=dino_multicrop,
            )

            # NaN watchdog
            if np.isnan(loss) or np.isinf(loss):
                log.error(f"[NaN WATCHDOG] loss={loss} at epoch {epoch+1} step {step} — saving emergency checkpoint")
                if is_main():
                    emerg_path = weight_dir / f"{run_name}_EMERGENCY_epoch{epoch+1:03d}.pt"
                    m = model.module if hasattr(model, "module") else model
                    _save_checkpoint(emerg_path, {
                        "epoch":      epoch,
                        "model":      m.state_dict(),
                        "optimizer":  optimizer.state_dict(),
                        "scheduler":  scheduler.state_dict(),
                        "cfg":        cfg,
                        "nan_at_step": step,
                        "rng_torch":  torch.get_rng_state(),
                        "rng_cuda":   torch.cuda.get_rng_state_all(),
                        "rng_numpy":  np.random.get_state(),
                        "rng_python": random.getstate(),
                    })
                nan_detected = True
                break

            epoch_loss += loss

        if nan_detected:
            break

        # Cosine+warmup scheduler steps once per epoch (not per batch)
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
                f"[{run_name}] epoch {epoch+1:03d}/{epochs} | "
                f"loss={epoch_loss:.4f} | mAP50={val_results['mAP50']:.3f} | "
                f"mAP50_95={current_map:.3f} | "
                f"F1_ped={val_results.get('F1_pedestrian',0):.3f} | "
                f"{elapsed:.1f}s"
            )

            # Telemetry
            telemetry = _gpu_telemetry()

            # Log to all trackers
            log_payload = {
                "train/loss":      epoch_loss,
                "train/lr":        scheduler.get_last_lr()[0],
                "val/mAP50":       val_results["mAP50"],
                "val/mAP50_95":    current_map,
                # Per-class AP50 (protocol metrics: mAP50, mAP50_95, per_class_AP50)
                "val/AP50_car":    val_results.get("AP50_car",        0),
                "val/AP50_ped":    val_results.get("AP50_pedestrian", 0),
                "val/AP50_truck":  val_results.get("AP50_truck",      0),
                # Per-class F1 (protocol metrics: per_class_F1, Pedestrian Pivot)
                "val/F1_car":      val_results.get("F1_car",          0),
                "val/F1_ped":      val_results.get("F1_pedestrian",   0),
                "val/F1_truck":    val_results.get("F1_truck",        0),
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
                    "rng_torch":  torch.get_rng_state(),
                    "rng_cuda":   torch.cuda.get_rng_state_all(),
                    "rng_numpy":  np.random.get_state(),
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
                    "rng_torch":  torch.get_rng_state(),
                    "rng_cuda":   torch.cuda.get_rng_state_all(),
                    "rng_numpy":  np.random.get_state(),
                    "rng_python": random.getstate(),
                })

        # Early stopping (all ranks check); skip patience during warmup / invalid mAP
        if stopper.step(current_map, epoch, cfg["training"]["warmup_epochs"]):
            if is_main():
                log.info(
                    f"[EARLY STOP] No mAP improvement for {stopper.patience} epochs "
                    f"(best={stopper.best:.4f}) — stopping at epoch {epoch+1}"
                )
                if mlflow_run:
                    try:
                        mlflow_run.set_tag(
                            "stopped_epoch", str(epoch + 1)
                        )
                    except Exception as e:
                        log.warning(f"MLflow stopped_epoch tag failed (non-fatal): {e}")
                if wandb_run:
                    wandb_run.summary["stopped_epoch"] = epoch + 1
            break

    # ---- Save final foundation weights + verify integrity --------------------
    if is_main():
        final_name = cfg["output"]["naming"].format(model=args.arch, level=args.level)
        final_path = weight_dir / final_name
        m = model.module if hasattr(model, "module") else model

        if hasattr(m, "save_weights"):
            m.save_weights(final_path)
            _sha256_sidecar = final_path.with_suffix(".sha256")
            _sha256_sidecar.write_text(_sha256(final_path))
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

        # Log artifact to MLflow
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
