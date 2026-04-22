# -*- coding: utf-8 -*-
"""
synth_train.py — BTL Phase 1: Synthetic Foundation (Full-Scale Training)

FORCED PARITY UPDATE: Overwritten with verified synth_pilot.py logic to guarantee
stability and consistency on the HPC cluster.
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, choices=["faster_rcnn", "dino"])
    parser.add_argument("--level", type=str, required=True, choices=["L1", "L2", "L3"])
    parser.add_argument("--config", type=str, default="phase1_model_training/configs/protocol.yaml")
    parser.add_argument("--data_dir", type=str, default="Datasets")
    parser.add_argument("--subset_ratio", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=-1)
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
        # Final fallback for cluster relative paths
        base_path = Path("Datasets") / "cache" / "btl" / "phase0_final" / cohort["name"]
        tar_paths = [str(p) for p in base_path.glob("*.tar")]

    if not tar_paths:
        raise FileNotFoundError(f"CRITICAL ERROR: No TAR shards found. Check data_dir: {args.data_dir}")

    # 3. Model & Data Initialization
    cfg["pilot_mode"] = False # Production Mode
    model = BTLLightningModule(cfg, args.arch, args.level)
    
    datamodule = BTLLightningDataModule(
        cfg, args.arch, args.level, tar_paths, subset_ratio=args.subset_ratio
    )

    # 4. HPC Production Configuration
    max_epochs = args.epochs if args.epochs != -1 else cfg["experiment"]["epochs"]
    
    checkpoint_callback = ModelCheckpoint(
        dirpath="weights",
        filename=f"{args.arch}_{args.level}-{{epoch:02d}}-{{val/classification/mAP50:.2f}}",
        monitor="val/classification/mAP50",
        mode="max",
        save_top_k=5,
        auto_insert_metric_name=False
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="step")
    logger = TensorBoardLogger("tb_logs", name=f"full_{args.arch}_{args.level}")

    # Trainer Factory (Total Parity with working Pilot)
    trainer = L.Trainer(
        max_epochs=max_epochs,
        num_sanity_val_steps=0,
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed" if cfg["training"]["amp"] else "32",
        callbacks=[checkpoint_callback, lr_monitor, BTLLoggerCallback(results_dir="results")],
        logger=logger,
        val_check_interval=1.0, 
        log_every_n_steps=50
    )

    log.info(f"[FULL_TRAIN] Starting Foundation Run: {args.arch} - {args.level}")
    trainer.fit(model, datamodule=datamodule)

if __name__ == "__main__":
    main()
