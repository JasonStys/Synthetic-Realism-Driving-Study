# -*- coding: utf-8 -*-
"""
synth_train.py — BTL Phase 1: Synthetic Foundation (Full Train)

Cloned from verified synth_pilot.py Golden Master.
Upgraded for full-scale production throughput on HPC cluster.
"""

import yaml
import argparse
import logging
from pathlib import Path

import torch
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger

from btl_lightning import BTLLightningModule, BTLLightningDataModule, BTLLoggerCallback

log = logging.getLogger("lightning.pytorch")

def main():
    # Guarantee deterministic initialization and data shuffling
    L.seed_everything(42, workers=True)
    
    # Season 2 HPC Stability: Use Tensor Cores for medium precision
    torch.set_float32_matmul_precision('medium')
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, choices=["faster_rcnn", "dino"])
    parser.add_argument("--level", type=str, required=True, choices=["L1", "L2", "L3"])
    parser.add_argument("--config", type=str, default="configs/protocol.yaml")
    parser.add_argument("--data_dir", type=str, default="Datasets")
    parser.add_argument("--subset_ratio", type=float, default=1.0) # Default to full for train
    args = parser.parse_args()

    # 1. Load Protocol Config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # 2. Shard Discovery
    data_root = Path(args.data_dir).resolve()
    cohort = cfg["data"]["cohorts"][args.level]
    base_path = data_root / "cache" / "btl" / "phase0_final" / cohort["name"]
    tar_paths = [str(p) for p in base_path.glob("*.tar")]
    
    if not tar_paths:
        tar_paths = [str(p) for p in data_root.glob("*.tar")]
        
    if not tar_paths:
        raise FileNotFoundError(f"TRAIN ERROR: No TAR shards found in {base_path}")

    # 3. Model & Data Initialization
    cfg["pilot_mode"] = False # Production Mode
    model = BTLLightningModule(cfg, args.arch, args.level)
    datamodule = BTLLightningDataModule(
        cfg, args.arch, args.level, tar_paths, subset_ratio=args.subset_ratio
    )

    # 4. Production Configuration
    checkpoint_callback = ModelCheckpoint(
        dirpath="/data/users/zartm001/weights/checkpoints",
        filename=f"{args.arch}_{args.level}_best",
        save_last=False,
        monitor="val/classification/mAP50",
        mode="max",
        save_top_k=1,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Trainer Factory (Full Scale Foundation Training)
    trainer = L.Trainer(
        max_epochs=cfg.get("experiment", {}).get("epochs", 100),
        num_sanity_val_steps=2,
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="auto",
        precision="16-mixed" if cfg["training"]["amp"] else "32",
        enable_checkpointing=True,
        callbacks=[checkpoint_callback, BTLLoggerCallback(results_dir="results")],
        logger=False,
        val_check_interval=1.0, 
        log_every_n_steps=50
    )

    # Preflight Check for Zero-Shot Evaluation paths
    kitti_json = Path("/data/users/peter337/Datasets/real/kitti/val_coco.json")
    kitti_img_dir = Path("/data/users/peter337/Datasets/real/kitti/images")
    if not kitti_json.exists():
        raise FileNotFoundError(f"[PREFLIGHT ERROR] KITTI annotations not found at {kitti_json}. Fix before starting a 5-epoch run!")
    if not kitti_img_dir.exists() or not kitti_img_dir.is_dir():
        raise FileNotFoundError(f"[PREFLIGHT ERROR] KITTI image directory missing or invalid at {kitti_img_dir}")
    log.info("[PREFLIGHT] Zero-Shot Evaluation paths verified.")

    log.info(f"[TRAIN] Launching Foundation Model: {args.arch} - {args.level}")
    trainer.fit(model, datamodule=datamodule)
    
    log.info(f"[TEST] Launching Zero-Shot Real Validation")
    trainer.test(model, datamodule=datamodule)
    
    import os
    os.makedirs("/data/users/zartm001/weights", exist_ok=True)
    trainer.save_checkpoint(f"/data/users/zartm001/weights/{args.arch}_{args.level}_final.ckpt")

if __name__ == "__main__":
    main()
