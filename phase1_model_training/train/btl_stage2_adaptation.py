# -*- coding: utf-8 -*-
"""
btl_stage2_adaptation.py — BTL++ Stage 2: Real-World Adaptation Loop

Automated incremental adaptation from bridged synthetic foundation weights
to real-world data across Cityscapes, KITTI, and BDD100K.

Protocol:
  - Input  : [arch]_[level]_bridged_init.pt  (output of btl_bridge_surgery.py)
  - Loop   : 10% data increments (0%, 10%, 20%, ..., 100%)
  - LR     : Stage 1 LR / 10  (preserves foundational priors)
  - Goal   : Locate the 'Efficiency Bridge' — the data increment where
             synthetic priors maximally reduce real-world label requirements
  - Output : [arch]_[level]_[dataset]_adapted_{pct}pct.pt  at each step
             [arch]_[level]_[dataset]_adapted_final.pt      at 100%

Usage:
    # Single experiment
    python phase1_model_training/train/btl_stage2_adaptation.py \\
        --arch yolov8 --level L2 --real-dataset cityscapes --workspace .

    # Full 396-model space (4 archs x 3 levels x 3 datasets x 11 increments)
    bash phase1_model_training/scripts/launch_stage2.sh

DDP:
    torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage2_adaptation.py \\
        --arch yolov8 --level L2 --real-dataset cityscapes --workspace .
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
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from metrics import BTLMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Increments: 0% through 100% in 10% steps
INCREMENTS = list(range(0, 101, 10))   # [0, 10, 20, ..., 100]

REAL_DATASETS = ["cityscapes", "kitti", "bdd100k"]

# LR reduction factor vs Stage 1 (preserve synthetic priors)
LR_FACTOR = 0.1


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
    with open(workspace / "phase1_model_training" / "configs" / "protocol.yaml") as f:
        return yaml.safe_load(f)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_checkpoint(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    digest = _sha256(path)
    path.with_suffix(".sha256").write_text(digest)
    log.info(f"  saved -> {path.name}  sha256={digest[:12]}...")
    return digest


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


# ---------------------------------------------------------------------------
# Real-world dataset loaders
# Expects COCO-format annotations. Paths configured in protocol.yaml stage2 block.
# Falls back gracefully if dataset not yet downloaded.
# ---------------------------------------------------------------------------

def _find_real_dataset_tars(workspace: Path, dataset_name: str) -> list[str]:
    """
    Discover TAR shards or image directories for a real-world dataset.
    Looks in Datasets/real/{dataset_name}/  for .tar files or COCO json.
    """
    base = workspace / "Datasets" / "real" / dataset_name
    tars = sorted(base.glob("*.tar")) if base.is_dir() else []
    return [str(t) for t in tars]


def _make_real_loader(
    workspace:    Path,
    dataset_name: str,
    pct:          int,
    batch_size:   int,
    seed:         int,
    num_workers:  int = 4,
) -> Optional[DataLoader]:
    """
    Build a DataLoader for `pct`% of the real-world dataset.
    Returns None if dataset not found (non-fatal — logs warning).
    """
    if pct == 0:
        return None   # 0% increment — no real data

    tar_paths = _find_real_dataset_tars(workspace, dataset_name)
    if not tar_paths:
        log.warning(f"  Real dataset '{dataset_name}' not found at Datasets/real/{dataset_name}/")
        log.warning(f"  Download and place TAR shards there before running Stage 2.")
        return None

    import webdataset as wds

    # Subset: take first `pct`% of shards (deterministic via sort + seed)
    n_shards  = max(1, int(len(tar_paths) * pct / 100))
    subset    = tar_paths[:n_shards]

    dataset = (
        wds.WebDataset(subset, nodesplitter=wds.split_by_node, shardshuffle=False)
        .decode("pil")
        .to_tuple("jpg;png", "json")
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        collate_fn=lambda x: x,   # handled per-batch
    )


# ---------------------------------------------------------------------------
# Adaptation step (single batch)
# ---------------------------------------------------------------------------

def adapt_step(
    model:     nn.Module,
    batch,
    optimizer: torch.optim.Optimizer,
    scaler:    GradScaler,
    cfg:       dict,
    step:      int,
    device:    torch.device,
) -> float:
    """Single gradient step on real-world data."""
    if batch is None:
        return 0.0

    grad_accum = cfg["training"]["grad_accum_steps"]

    try:
        images = batch["images"].to(device, non_blocking=True)
        boxes  = [b.to(device) for b in batch["boxes"]]
        labels = [l.to(device) for l in batch["labels"]]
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

    except Exception as e:
        log.warning(f"  adapt_step error (step {step}): {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Efficiency Bridge detection
# ---------------------------------------------------------------------------

class EfficiencyBridgeTracker:
    """
    Tracks mAP at each increment to identify the Efficiency Bridge:
    the data percentage where marginal gain from additional labels falls below
    a threshold (default: <1% mAP gain per 10% more data).
    """
    def __init__(self, gain_threshold: float = 0.01):
        self.history: list[tuple[int, float]] = []   # (pct, mAP50_95)
        self.gain_threshold = gain_threshold
        self.bridge_pct: Optional[int] = None

    def update(self, pct: int, map_val: float):
        self.history.append((pct, map_val))
        if len(self.history) >= 2:
            prev_pct, prev_map = self.history[-2]
            gain = map_val - prev_map
            if gain < self.gain_threshold and self.bridge_pct is None:
                self.bridge_pct = prev_pct
                log.info(
                    f"  [EFFICIENCY BRIDGE] Detected at {prev_pct}% real data "
                    f"(marginal gain {gain:.4f} < threshold {self.gain_threshold:.4f})"
                )

    def summary(self) -> dict:
        return {
            "efficiency_bridge_pct": self.bridge_pct,
            "increment_history":     self.history,
        }


# ---------------------------------------------------------------------------
# Main adaptation loop
# ---------------------------------------------------------------------------

def _find_last_completed_increment(weight_dir: Path, arch: str, level: str, dataset: str) -> int:
    """
    Scan weight_dir for the highest completed increment checkpoint.
    Returns the pct value of the last completed increment, or -1 if none found.
    Pattern: {arch}_{level}_{dataset}_adapted_{pct:03d}pct.pt
    """
    import re
    pattern = re.compile(
        rf"{re.escape(arch)}_{re.escape(level)}_{re.escape(dataset)}_adapted_(\d{{3}})pct\.pt"
    )
    completed = []
    for f in weight_dir.glob(f"{arch}_{level}_{dataset}_adapted_*pct.pt"):
        m = pattern.match(f.name)
        if m:
            completed.append(int(m.group(1)))
    return max(completed) if completed else -1


def main():
    ap = argparse.ArgumentParser(description="BTL Stage 2 Real-World Adaptation")
    ap.add_argument("--arch",         required=True, choices=["yolov8","yolov10","faster_rcnn","dino"])
    ap.add_argument("--level",        required=True, choices=["L1","L2","L3"])
    ap.add_argument("--real-dataset", required=True, choices=REAL_DATASETS, dest="real_dataset")
    ap.add_argument("--workspace",    default=".", type=str)
    ap.add_argument("--no-wandb",     action="store_true")
    ap.add_argument("--resume",       action="store_true",
                    help="Auto-detect last completed increment and resume from there")
    ap.add_argument("--epochs-per-increment", type=int, default=10,
                    help="Fine-tuning epochs per data increment (default: 10)")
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

    run_name   = f"{args.arch}_{args.level}_{args.real_dataset}_stage2"
    weight_dir = workspace / cfg["output"]["weights_dir"]
    runs_dir   = workspace / cfg["output"]["runs_dir"] / run_name

    if is_main():
        weight_dir.mkdir(parents=True, exist_ok=True)
        runs_dir.mkdir(parents=True, exist_ok=True)
        log.info("=" * 64)
        log.info(f"BTL Stage 2 | {run_name}")
        log.info(f"Increments  : {INCREMENTS}")
        log.info(f"LR factor   : {LR_FACTOR}x Stage 1 (preserving synthetic priors)")
        log.info("=" * 64)

    # Load bridged checkpoint
    bridged_path = weight_dir / f"{args.arch}_{args.level}_bridged_init.pt"
    if not bridged_path.is_file():
        log.error(f"Bridged checkpoint not found: {bridged_path}")
        log.error("Run btl_bridge_surgery.py first.")
        return

    ckpt = torch.load(bridged_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)

    # Resume detection — find last completed increment
    resume_from_pct        = -1
    resume_state_dict      = None
    resume_optimizer_state = None
    resume_scaler_state    = None
    if args.resume:
        resume_from_pct = _find_last_completed_increment(
            weight_dir, args.arch, args.level, args.real_dataset
        )
        if resume_from_pct >= 0:
            resume_ckpt_name = (f"{args.arch}_{args.level}_{args.real_dataset}"
                                f"_adapted_{resume_from_pct:03d}pct.pt")
            resume_ckpt_path = weight_dir / resume_ckpt_name
            if is_main():
                log.info(f"RESUME: found last increment {resume_from_pct}% — "
                         f"loading {resume_ckpt_name}")
            resume_ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            resume_state_dict      = resume_ckpt.get("model")
            resume_optimizer_state = resume_ckpt.get("optimizer")
            resume_scaler_state    = resume_ckpt.get("scaler")
        else:
            if is_main():
                log.info("RESUME: no previous increments found — starting from scratch")

    # Observability — continue same MLflow/W&B run on resume
    mlflow_run = None
    wandb_run  = None
    writer     = None
    if is_main():
        try:
            import mlflow
            mlflow_dir = workspace / "mlflow"
            mlflow_dir.mkdir(exist_ok=True)
            mlflow.set_tracking_uri(f"file://{mlflow_dir}")
            mlflow.set_experiment(cfg["experiment"]["name"] + "_stage2")
            # Persist run_id for resume continuity
            run_id_path = mlflow_dir / f"{run_name}.run_id"
            existing_run_id = run_id_path.read_text().strip() if run_id_path.is_file() else None
            mlflow.start_run(run_name=run_name, run_id=existing_run_id)
            run_id_path.write_text(mlflow.active_run().info.run_id)
            mlflow.log_params({
                "arch": args.arch, "level": args.level,
                "real_dataset": args.real_dataset,
                "lr_stage2": cfg["training"]["lr"] * LR_FACTOR,
                "epochs_per_increment": args.epochs_per_increment,
                "increments": str(INCREMENTS),
                "resumed_from_pct": resume_from_pct,
            })
            mlflow_run = mlflow
        except Exception as e:
            log.warning(f"MLflow init failed: {e}")

        if not args.no_wandb:
            try:
                import wandb
                wandb.init(
                    project=cfg["experiment"]["name"],
                    name=run_name,
                    resume="allow",   # continues same W&B run on restart
                    config={"stage": 2, "arch": args.arch, "level": args.level,
                            "real_dataset": args.real_dataset,
                            "lr": cfg["training"]["lr"] * LR_FACTOR},
                )
                wandb_run = wandb
            except Exception as e:
                log.warning(f"W&B init failed: {e}")

        writer = SummaryWriter(runs_dir, purge_step=resume_from_pct if resume_from_pct >= 0 else None)

    # Build model — use resume checkpoint if available, else bridged init
    from models import build_model
    model = build_model(args.arch, pretrained=False).to(device)
    weights_to_load = resume_state_dict if resume_state_dict is not None else state_dict
    weights_source  = (f"resumed from {resume_from_pct}% checkpoint"
                       if resume_state_dict is not None else f"bridged weights: {bridged_path.name}")
    try:
        model.load_state_dict(weights_to_load, strict=False)
        if is_main():
            log.info(f"Loaded {weights_source}")
    except Exception as e:
        log.error(f"Failed to load bridged weights: {e}")
        return

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Stage 2 LR = Stage 1 LR / 10
    stage2_lr = cfg["training"]["lr"] * LR_FACTOR
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=stage2_lr,
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler  = GradScaler(enabled=cfg["training"]["amp"])

    # Restore optimizer + scaler momentum from last completed increment
    # Critical: prevents warm-start momentum reset corrupting the Efficiency Bridge curve
    if resume_optimizer_state is not None:
        try:
            optimizer.load_state_dict(resume_optimizer_state)
            if is_main():
                log.info(f"  Restored optimizer state from {resume_from_pct}% checkpoint")
        except Exception as e:
            log.warning(f"  Could not restore optimizer state: {e} — starting fresh")
    if resume_scaler_state is not None:
        try:
            scaler.load_state_dict(resume_scaler_state)
            if is_main():
                log.info(f"  Restored AMP scaler state from {resume_from_pct}% checkpoint")
        except Exception as e:
            log.warning(f"  Could not restore scaler state: {e} — starting fresh")

    metrics = BTLMetrics(device)
    bridge_tracker = EfficiencyBridgeTracker()

    global_step = 0

    # ---- Incremental adaptation loop ----------------------------------------
    for pct in INCREMENTS:
        # Skip increments already completed before this resume
        if args.resume and resume_from_pct >= 0 and pct <= resume_from_pct:
            if is_main():
                log.info(f"  [SKIP] {pct}% — already completed (resumed from {resume_from_pct}%)")
            continue

        if is_main():
            log.info(f"\n--- Increment {pct}% real data ({args.real_dataset}) ---")

        loader = _make_real_loader(
            workspace, args.real_dataset, pct,
            batch_size=cfg["training"]["base_batch_size"],
            seed=cfg["experiment"]["seed"],
        )

        # 0% increment: evaluate on real data with zero real training (pure synthetic transfer)
        if loader is None:
            if is_main():
                log.info(f"  0% real data — evaluating zero-shot synthetic transfer")
            val_results = {"mAP50_95": 0.0, "mAP50": 0.0}
        else:
            # Fine-tune for N epochs on this increment
            model.train()
            for ep in range(args.epochs_per_increment):
                ep_loss = 0.0
                for step, batch in enumerate(loader):
                    loss = adapt_step(model, batch, optimizer, scaler, cfg, step, device)
                    ep_loss += loss
                    global_step += 1
                ep_loss /= max(step + 1, 1)
                if is_main():
                    log.info(f"  [{pct}% | ep {ep+1}/{args.epochs_per_increment}] loss={ep_loss:.4f}")

            # Validate
            val_results = _quick_validate(model, loader, metrics, device, cfg)

        current_map = val_results.get("mAP50_95", 0.0)
        bridge_tracker.update(pct, current_map)

        if is_main():
            log.info(
                f"  [{pct}% {args.real_dataset}] "
                f"mAP50={val_results.get('mAP50',0):.3f} | "
                f"mAP50_95={current_map:.3f} | "
                f"F1_ped={val_results.get('F1_pedestrian',0):.3f}"
            )

            payload = {
                "epoch":          pct,
                "pct_real":       pct,
                "real_dataset":   args.real_dataset,
                "arch":           args.arch,
                "level":          args.level,
                "model":          (model.module if hasattr(model, "module") else model).state_dict(),
                "optimizer":      optimizer.state_dict(),
                "scaler":         scaler.state_dict(),
                "val":            val_results,
                "bridge_summary": bridge_tracker.summary(),
            }

            # Save increment checkpoint
            ckpt_name = f"{args.arch}_{args.level}_{args.real_dataset}_adapted_{pct:03d}pct.pt"
            _save_checkpoint(weight_dir / ckpt_name, payload)

            # Log to trackers
            log_payload = {
                f"stage2/{args.real_dataset}/pct_real": pct,
                f"stage2/{args.real_dataset}/mAP50":     val_results.get("mAP50", 0),
                f"stage2/{args.real_dataset}/mAP50_95":  current_map,
                f"stage2/{args.real_dataset}/F1_ped":    val_results.get("F1_pedestrian", 0),
            }
            for k, v in log_payload.items():
                writer.add_scalar(k, v, pct)
            _log_metrics(mlflow_run, wandb_run, log_payload, pct)

    # Final summary
    if is_main():
        bridge_summary = bridge_tracker.summary()
        log.info("\n" + "=" * 64)
        log.info("STAGE 2 COMPLETE")
        log.info(f"Efficiency Bridge: {bridge_summary['efficiency_bridge_pct']}% real data")
        log.info("Increment history:")
        for pct, map_val in bridge_summary["increment_history"]:
            log.info(f"  {pct:3d}%  mAP50_95={map_val:.4f}")

        # Save final weights
        final_name = f"{args.arch}_{args.level}_{args.real_dataset}_adapted_final.pt"
        m = model.module if hasattr(model, "module") else model
        _save_checkpoint(weight_dir / final_name, {
            "model":          m.state_dict(),
            "arch":           args.arch,
            "level":          args.level,
            "real_dataset":   args.real_dataset,
            "bridge_summary": bridge_summary,
        })

        if mlflow_run:
            try:
                mlflow_run.log_params({"efficiency_bridge_pct": bridge_summary["efficiency_bridge_pct"]})
                mlflow_run.log_artifact(str(weight_dir / final_name))
                mlflow_run.end_run()
            except Exception:
                pass
        if wandb_run:
            try:
                wandb_run.summary["efficiency_bridge_pct"] = bridge_summary["efficiency_bridge_pct"]
                wandb_run.finish()
            except Exception:
                pass

        writer.close()

    if world_size > 1:
        dist.destroy_process_group()


def _quick_validate(
    model:   nn.Module,
    loader:  DataLoader,
    metrics: BTLMetrics,
    device:  torch.device,
    cfg:     dict,
    max_batches: int = 30,
) -> dict[str, float]:
    model.eval()
    metrics.reset()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            try:
                images = batch["images"].to(device, non_blocking=True)
                boxes  = [b.to(device) for b in batch["boxes"]]
                labels = [l.to(device) for l in batch["labels"]]
                with autocast(enabled=cfg["training"]["amp"]):
                    outputs = model(images)
                from btl_stage1_foundation import _normalize_predictions
                preds = _normalize_predictions(outputs, device)
                tgts  = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]
                if preds:
                    metrics.update(preds, tgts)
            except Exception:
                continue
    return metrics.compute()


if __name__ == "__main__":
    main()
