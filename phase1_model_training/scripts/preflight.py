# -*- coding: utf-8 -*-
"""
preflight.py — Verify the Phase 1 environment before launching training.

Checks:
  1. GPU count + VRAM
  2. Required packages
  3. TAR shards / COCO JSONs present for each cohort
  4. Scale records exist (standardization ran)
  5. Virtual batch size >= 64
"""

import subprocess
import sys
from pathlib import Path

import yaml

WORKSPACE = Path(__file__).resolve().parents[2]
PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def check_gpus():
    try:
        import torch
        n = torch.cuda.device_count()
        vrams = [torch.cuda.get_device_properties(i).total_memory // (1024**3) for i in range(n)]
        print(f"  {PASS} GPUs: {n}x  VRAM: {vrams} GB")
        if n < 2:
            print(f"  {WARN} Only {n} GPU(s) — DDP will run on 1 GPU (slower)")
        return True
    except Exception as e:
        print(f"  {FAIL} GPU check failed: {e}")
        return False


def check_packages():
    required = ["torch", "torchvision", "webdataset", "ultralytics",
                "torchmetrics", "yaml", "PIL", "numpy"]
    ok = True
    for pkg in required:
        try:
            __import__(pkg.replace("PIL", "PIL.Image").split(".")[0])
            print(f"  {PASS} {pkg}")
        except ImportError:
            print(f"  {FAIL} {pkg} not installed")
            ok = False
    return ok


def check_data(cfg):
    ok = True
    cache_root = WORKSPACE / "Datasets" / "cache" / "btl" / "phase0_final"

    for level, cohort in cfg["data"]["cohorts"].items():
        name = cohort["name"]
        cohort_dir = cache_root / name

        coco = cohort_dir / "train_coco.json"
        scale = cohort_dir / "scale_record.json"
        paths = cohort_dir / "train_image_paths.txt"

        status = PASS
        issues = []
        if not coco.is_file():   issues.append("train_coco.json missing")
        if not scale.is_file():  issues.append("scale_record.json missing — run standardization")
        if not paths.is_file():  issues.append("train_image_paths.txt missing")
        if paths.is_file():
            n = sum(1 for _ in paths.read_text().splitlines() if _.strip())
            if n != cfg["data"]["volume"]:
                issues.append(f"volume={n} != {cfg['data']['volume']}")

        if issues:
            status = FAIL
            ok = False

        print(f"  {status} {level} {name}: {', '.join(issues) if issues else 'OK'}")

    return ok


def check_virtual_batch(cfg):
    bs   = cfg["training"]["base_batch_size"]
    ngpu = cfg["hardware"]["gpus"]
    ga   = cfg["training"]["grad_accum_steps"]
    vbs  = bs * ngpu * ga
    status = PASS if vbs >= 64 else WARN
    print(f"  {status} Virtual batch size: {bs} x {ngpu} GPUs x {ga} accum = {vbs}"
          + (" (>=64 OK)" if vbs >= 64 else " (< 64 — consider increasing grad_accum_steps)"))
    return vbs >= 64


def main():
    cfg_path = WORKSPACE / "phase1_model_training" / "configs" / "protocol.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    print("=" * 60)
    print("BTL Phase 1 Preflight Check")
    print("=" * 60)

    results = []
    print("\n[GPUs]")
    results.append(check_gpus())
    print("\n[Packages]")
    results.append(check_packages())
    print("\n[Data]")
    results.append(check_data(cfg))
    print("\n[Training Config]")
    results.append(check_virtual_batch(cfg))

    print("\n" + "=" * 60)
    if all(results):
        print("PREFLIGHT: ALL PASS — ready to launch training")
    else:
        print("PREFLIGHT: FAILURES DETECTED — fix before launching")
        sys.exit(1)


if __name__ == "__main__":
    main()
