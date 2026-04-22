# -*- coding: utf-8 -*-
"""
btl_sanitizer.py — BTL Global Health Sanitizer

Performs a pre-flight "Sanity Check" on all model architectures and dataset levels.
Ensures VRAM safety and decoupled strictness for HPC environments.
"""

import os
import sys
import gc
import torch
import yaml
import argparse
import logging
from pathlib import Path
import lightning as L

# Import project components
from btl_lightning import BTLLightningModule, BTLLightningDataModule

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger("btl_sanitizer")

def cleanup():
    """Explicit VRAM and Python GC cleanup."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    gc.collect()

def run_diagnostic(cfg, arch, level, data_dir):
    """Runs a single fast_dev_run for a specific configuration."""
    logger.info(f"Testing Config: ARCH={arch} | LEVEL={level}")
    
    try:
        # 1. Shard Discovery
        data_root = Path(data_dir)
        cohort = cfg["data"]["cohorts"][level]
        base_path = data_root / "cache" / "btl" / "phase0_final" / cohort["name"]
        tar_paths = [str(p) for p in base_path.glob("*.tar")]
        
        if not tar_paths:
            # Fallback scan
            tar_paths = [str(p) for p in Path(data_dir).glob("*.tar")]
            
        if not tar_paths:
            raise FileNotFoundError(f"No TAR shards found for {level} in {base_path}")

        # 2. Initialization
        model = BTLLightningModule(cfg, arch, level)
        datamodule = BTLLightningDataModule(cfg, arch, level, tar_paths, subset_ratio=1.0)
        
        # 3. Fast Dev Run (Dry-run Hardware Handshake)
        trainer = L.Trainer(
            fast_dev_run=1,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            precision="16-mixed" if cfg["training"]["amp"] else "32",
        )
        
        trainer.fit(model, datamodule=datamodule)
        
        # Cleanup
        del model
        del datamodule
        del trainer
        cleanup()
        return True, "SUCCESS"

    except Exception as e:
        cleanup()
        return False, str(e)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, help="Current requested architecture")
    parser.add_argument("--level", type=str, required=True, help="Current requested level")
    parser.add_argument("--config", type=str, default="phase1_model_training/configs/protocol.yaml")
    parser.add_argument("--data_dir", type=str, default="/data/users/peter337/Datasets")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    architectures = ["faster_rcnn", "dino"]
    levels = ["L1", "L2", "L3"]
    
    results = []
    current_config_passed = True
    
    print("\n" + "="*60)
    print("BTL PRE-FLIGHT GLOBAL HEALTH CHECK")
    print("="*60)
    
    for arch in architectures:
        for level in levels:
            passed, msg = run_diagnostic(cfg, arch, level, args.data_dir)
            
            status = "[PASSED]" if passed else "[FAILED]"
            results.append((arch, level, status, msg))
            
            # Check if this is the "Requested" config that must pass
            if arch == args.arch and level == args.level:
                if not passed:
                    current_config_passed = False

    # Summary Table
    print("\n" + "-"*60)
    print(f"{'ARCH':<15} | {'LEVEL':<6} | {'STATUS':<10} | {'MESSAGE'}")
    print("-"*60)
    for arch, level, status, msg in results:
        # Truncate message for table
        short_msg = (msg[:40] + '..') if len(msg) > 40 else msg
        print(f"{arch:<15} | {level:<6} | {status:<10} | {short_msg}")
    print("-"*60)

    if not current_config_passed:
        print(f"\nFATAL: The requested configuration ({args.arch}/{args.level}) FAILED the sanity check.")
        print("Aborting Slurm job.")
        sys.exit(1)
    else:
        print(f"\nSUCCESS: The requested configuration ({args.arch}/{args.level}) passed sanity check.")
        print("Proceeding to main training loop...\n")
        sys.exit(0)

if __name__ == "__main__":
    main()
