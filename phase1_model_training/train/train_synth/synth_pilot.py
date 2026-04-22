# -*- coding: utf-8 -*-
"""
synth_pilot.py — Synthetic-Only Eval Pipeline (Micro-Pilot Mode)

Refactored to Lightning for total code parity with production.
Enables rapid verification of stability, coordinate mapping, and telemetry.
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
    parser.add_argument("--config", type=str, default="configs/protocol.yaml")
    parser.add_argument("--data_dir", type=str, default="Datasets")
    parser.add_argument("--subset_ratio", type=float, default=0.1)
    args = parser.parse_args()

    # 1. Load Protocol Config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    # Season 2: Aggressive LR for Sprint Pilot (mAP signal target)
    cfg["training"]["lr"] = 0.05 

    # 2. Shard Discovery
    data_root = Path(args.data_dir).resolve()
    cohort = cfg["data"]["cohorts"][args.level]
    base_path = data_root / "cache" / "btl" / "phase0_final" / cohort["name"]
    tar_paths = [str(p) for p in base_path.glob("*.tar")]
    
    if not tar_paths:
        tar_paths = [str(p) for p in data_root.glob("*.tar")]
        
    if not tar_paths:
        raise FileNotFoundError(f"PILOT ERROR: No TAR shards found in {base_path}")

    # 3. Model & Data Initialization
    cfg["pilot_mode"] = True # Season 2: Enable Nitro Speed Override
    model = BTLLightningModule(cfg, args.arch, args.level)
    
    # Season 2: Scale validation steps to the subset ratio for immediate feedback
    datamodule = BTLLightningDataModule(
        cfg, args.arch, args.level, tar_paths, subset_ratio=args.subset_ratio
    )

    # 4. Micro-Pilot Configuration (Rapid Verification)
    checkpoint_callback = ModelCheckpoint(
        dirpath="weights",
        filename=f"{args.arch}_{args.level}_pilot-{{epoch:02d}}-{{val/classification/mAP50:.2f}}",
        monitor="val/classification/mAP50",
        mode="max",
        save_top_k=1,
        auto_insert_metric_name=False
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="step")
    logger = TensorBoardLogger("tb_logs", name=f"pilot_{args.arch}_{args.level}")

    # Trainer Factory (Sprint Pilot - 200 Training Steps for mAP > 0.0)
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=200,
        limit_val_batches=50,
        num_sanity_val_steps=0,
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed" if cfg["training"]["amp"] else "32",
        callbacks=[checkpoint_callback, lr_monitor, BTLLoggerCallback(results_dir="results")],
        logger=logger,
        val_check_interval=1.0, 
        log_every_n_steps=10
    )

    log.info(f"[PILOT] Starting Micro-Verification: {args.arch} - {args.level}")
    trainer.fit(model, datamodule=datamodule)

if __name__ == "__main__":
    main()
