# -*- coding: utf-8 -*-
"""
btl_bridge_surgery.py — FC Reinitialization Surgery (BTL++ Bridge)

Bridges Stage 1 (Synthetic Foundation) → Stage 2 (Real-World Adaptation) by
stripping simulation fingerprints from the final classification head and
reinitializing with random weights (μ=0, σ=0.01).

Surgery protocol:
  1. Load [model]_[level]_foundation.pt
  2. Identify the final FC / classification head for each architecture:
       YOLOv8/v10  — Detect head cv3 (classification convolutions)
       Faster R-CNN — roi_heads.box_predictor (cls_score + bbox_pred)
       DINO         — cls_head Linear layers
  3. Reinitialize identified layers: weight ~ N(0, 0.01), bias = 0
  4. Verify SHA-256 integrity of source checkpoint
  5. Save as [model]_[level]_bridged_init.pt with new SHA-256 sidecar

Usage:
    python phase1_model_training/train/btl_bridge_surgery.py \\
        --arch yolov8 --level L2 --workspace .

    # All 12 models at once
    python phase1_model_training/train/btl_bridge_surgery.py \\
        --all --workspace .
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ARCHS  = ["yolov8", "yolov10", "faster_rcnn", "dino"]
LEVELS = ["L1", "L2", "L3"]
REINIT_STD = 0.01   # σ for N(0, σ) reinitialization


# ---------------------------------------------------------------------------
# SHA-256 helpers (matches btl_stage1_foundation.py)
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_source(path: Path) -> bool:
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file():
        log.warning(f"  No SHA sidecar for {path.name} — skipping source integrity check")
        return True
    expected = sidecar.read_text().strip()
    actual   = _sha256(path)
    if expected != actual:
        log.error(f"  SOURCE INTEGRITY FAIL: {path.name}")
        log.error(f"    expected {expected[:16]}... got {actual[:16]}...")
        return False
    log.info(f"  Source integrity OK: {path.name}")
    return True


def _save_bridged(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    digest = _sha256(path)
    path.with_suffix(".sha256").write_text(digest)
    log.info(f"  Bridged checkpoint -> {path.name}  sha256={digest[:12]}...")
    return digest


# ---------------------------------------------------------------------------
# Architecture-specific surgery
# ---------------------------------------------------------------------------

def _reinit_tensor(tensor: torch.Tensor, std: float = REINIT_STD):
    """In-place reinitialization: weight ~ N(0, std), bias = 0."""
    nn.init.normal_(tensor, mean=0.0, std=std)


def _reinit_module(module: nn.Module, std: float = REINIT_STD):
    """Reinitialize all weight/bias parameters in a module."""
    for name, param in module.named_parameters(recurse=True):
        if "weight" in name:
            nn.init.normal_(param.data, mean=0.0, std=std)
        elif "bias" in name:
            nn.init.zeros_(param.data)


def _surgery_yolo(state_dict: dict, std: float = REINIT_STD) -> tuple[dict, list[str]]:
    """
    YOLOv8/v10 surgery: reinitialize cv3 (classification conv) layers in Detect head.
    cv2 = box regression (preserve), cv3 = class prediction (reinitialize).
    Also reinitializes any Linear layers named 'cls' or 'class'.
    """
    reinited = []
    for key in list(state_dict.keys()):
        k_lower = key.lower()
        # Target: cv3 convolutions and any explicit class head layers
        is_cls_conv = (
            ".cv3." in key or
            "detect.cv3" in k_lower or
            ".cls." in k_lower or
            "class_pred" in k_lower
        )
        if is_cls_conv:
            t = state_dict[key]
            if "weight" in key:
                nn.init.normal_(t, mean=0.0, std=std)
            elif "bias" in key:
                nn.init.zeros_(t)
            reinited.append(key)
    return state_dict, reinited


def _surgery_faster_rcnn(state_dict: dict, std: float = REINIT_STD) -> tuple[dict, list[str]]:
    """
    Faster R-CNN surgery: reinitialize box_predictor (cls_score + bbox_pred).
    Preserves backbone and FPN — only strips the RoI classification head.
    """
    reinited = []
    target_prefixes = (
        "roi_heads.box_predictor.cls_score",
        "roi_heads.box_predictor.bbox_pred",
    )
    for key in list(state_dict.keys()):
        if any(key.startswith(p) for p in target_prefixes):
            t = state_dict[key]
            if "weight" in key:
                nn.init.normal_(t, mean=0.0, std=std)
            elif "bias" in key:
                nn.init.zeros_(t)
            reinited.append(key)
    return state_dict, reinited


def _surgery_dino(state_dict: dict, std: float = REINIT_STD) -> tuple[dict, list[str]]:
    """
    DINO surgery: reinitialize cls_head Linear layers.
    Preserves ViT backbone patch embeddings and attention — strips only the
    detection classification head that learned synthetic-specific logits.
    """
    reinited = []
    target_prefix = "cls_head."
    for key in list(state_dict.keys()):
        if key.startswith(target_prefix):
            t = state_dict[key]
            if "weight" in key:
                nn.init.normal_(t, mean=0.0, std=std)
            elif "bias" in key:
                nn.init.zeros_(t)
            reinited.append(key)
    return state_dict, reinited


def _apply_surgery(arch: str, state_dict: dict) -> tuple[dict, list[str]]:
    arch = arch.lower()
    if arch in ("yolov8", "yolov10"):
        return _surgery_yolo(state_dict)
    elif arch in ("faster_rcnn", "fasterrcnn"):
        return _surgery_faster_rcnn(state_dict)
    elif arch == "dino":
        return _surgery_dino(state_dict)
    else:
        raise ValueError(f"Unknown arch for surgery: {arch}")


# ---------------------------------------------------------------------------
# Main surgery routine
# ---------------------------------------------------------------------------

def run_surgery(
    arch:       str,
    level:      str,
    weight_dir: Path,
) -> Optional[Path]:
    src_name = f"{arch}_{level}_foundation.pt"
    src_path = weight_dir / src_name

    if not src_path.is_file():
        # Try best checkpoint
        best_path = weight_dir / f"{arch}_{level}_best.pt"
        if best_path.is_file():
            src_path = best_path
            log.warning(f"  foundation.pt not found — using best.pt: {best_path.name}")
        else:
            log.error(f"  SKIP: no foundation or best checkpoint for {arch}_{level}")
            return None

    log.info(f"\n[{arch.upper()} | {level}] Bridge Surgery")
    log.info(f"  Source: {src_path.name}")

    # Verify source integrity
    if not _verify_source(src_path):
        log.error(f"  ABORT: source checkpoint failed integrity check")
        return None

    # Load checkpoint
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)

    # Extract state dict — handle both raw state_dict and wrapped checkpoints
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        state_dict = ckpt["model"]
        meta = {k: v for k, v in ckpt.items() if k != "model"}
    elif isinstance(ckpt, dict) and any(k.startswith(("backbone", "roi_heads", "model.", "cls_head")) for k in ckpt.keys()):
        state_dict = ckpt
        meta = {}
    else:
        state_dict = ckpt
        meta = {}

    n_params_before = len(state_dict)

    # Apply surgery
    state_dict, reinited_keys = _apply_surgery(arch, state_dict)

    log.info(f"  Layers reinitalized : {len(reinited_keys)}")
    if reinited_keys:
        for k in reinited_keys[:8]:
            log.info(f"    {k}")
        if len(reinited_keys) > 8:
            log.info(f"    ... and {len(reinited_keys) - 8} more")
    else:
        log.warning(f"  WARNING: No layers matched surgery criteria for {arch} — check state_dict key names")

    # Save bridged checkpoint
    out_name = f"{arch}_{level}_bridged_init.pt"
    out_path = weight_dir / out_name
    _save_bridged(out_path, {
        **meta,
        "model":          state_dict,
        "arch":           arch,
        "level":          level,
        "stage":          "bridged_init",
        "reinited_keys":  reinited_keys,
        "reinit_std":     REINIT_STD,
        "source":         str(src_path),
    })

    log.info(f"  Ready for Stage 2: {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="BTL Bridge Surgery — FC Reinitialization")
    ap.add_argument("--arch",      choices=ARCHS,  default=None)
    ap.add_argument("--level",     choices=LEVELS, default=None)
    ap.add_argument("--all",       action="store_true", help="run surgery on all 12 checkpoints")
    ap.add_argument("--workspace", default=".", type=str)
    args = ap.parse_args()

    import yaml
    workspace  = Path(args.workspace).resolve()
    cfg_path   = workspace / "phase1_model_training" / "configs" / "protocol.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    weight_dir = workspace / cfg["output"]["weights_dir"]

    if args.all:
        pairs = [(a, l) for a in ARCHS for l in LEVELS]
    elif args.arch and args.level:
        pairs = [(args.arch, args.level)]
    else:
        ap.error("Specify --arch + --level, or --all")

    log.info("=" * 64)
    log.info("BTL BRIDGE SURGERY — FC Reinitialization")
    log.info(f"Targets: {len(pairs)} checkpoints")
    log.info("=" * 64)

    results = {}
    for arch, level in pairs:
        out = run_surgery(arch, level, weight_dir)
        results[f"{arch}_{level}"] = "OK" if out else "FAIL"

    log.info("\n" + "=" * 64)
    log.info("SURGERY SUMMARY")
    for k, v in results.items():
        log.info(f"  {k:30s}  {v}")

    failures = [k for k, v in results.items() if v == "FAIL"]
    if failures:
        log.error(f"\n{len(failures)} failures — resolve before Stage 2")
    else:
        log.info("\nAll surgeries complete — bridged checkpoints ready for Stage 2")


if __name__ == "__main__":
    main()
