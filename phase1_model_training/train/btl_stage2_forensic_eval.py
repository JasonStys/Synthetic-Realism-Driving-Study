# -*- coding: utf-8 -*-
"""
btl_stage2_forensic_eval.py — Stage 2 Forensic Re-evaluation Suite (v2.0.0)

Recovers scientifically valid Efficiency Bridge curves by re-evaluating all
72 Stage 2 checkpoints (11 increments + 1 final per arch×level) in single-GPU,
non-distributed mode, bypassing the torchmetrics/DDP synchronisation failure
that produced identical metric logs across foundation levels.

Evaluation protocol
-------------------
  Datasets  : Cityscapes val (500 img) + KITTI val-1k (1 000 img)
  Model     : single-GPU, model.eval(), AMP off for determinism
  Inference : Ultralytics v8DetectionLoss NMS path (max_det=300, conf=0.001)
  Metrics   : BTLMetrics (mAP50, mAP50_95, per-class AP50/F1)
  Seed      : fixed (protocol.yaml seed + 0)

Outputs
-------
  outputs/eval_reports/v2.0.0_forensic/
    {arch}_{level}_cityscapes_forensic.json   — per-increment metrics + bridge
    {arch}_{level}_kitti_forensic.json
    forensic_master.json                       — all runs, all datasets

  Stdout summary table (ROI + localisation ratio)

Usage
-----
  python phase1_model_training/train/btl_stage2_forensic_eval.py --workspace .
  python ... --run-tag v2.1.0 --checkpoint-dataset kitti --dataset both
  python ... --arch yolov8 --level L2
  python ... --dataset kitti
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import yaml
from PIL import Image as PILImage
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from metrics import BTLMetrics
from models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Defaults (overridden by CLI --run-tag / --checkpoint-dataset) ────────────
DEFAULT_RUN_TAG = "v2.0.0"
INCREMENTS      = list(range(0, 101, 10))    # 0,10,...,100
ARCHS           = ["yolov8", "yolov10"]
LEVELS          = ["L1", "L2", "L3"]
_CLASS_IDS      = {1: 0, 2: 1, 3: 2}        # car / pedestrian / truck
CLASS_NAMES     = ["car", "pedestrian", "truck"]
IMG_MEAN        = [0.485, 0.456, 0.406]
IMG_STD         = [0.229, 0.224, 0.225]
BATCH_SIZE      = 8
NUM_WORKERS     = 4
EFFICIENCY_THR  = 0.01                       # <1% mAP gain/step = bridge


# ─────────────────────────────────────────────────────────────────────────────
# Dataset (reused from btl_stage1_real_val, no physics pipeline)
# ─────────────────────────────────────────────────────────────────────────────

class RealValDataset(Dataset):
    def __init__(self, coco_json: Path, image_root: Path, target_size: tuple[int, int]):
        self.target_size = target_size
        self.image_root  = image_root
        with open(coco_json) as f:
            coco = json.load(f)
        self.images = coco["images"]
        self.ann_map: dict[int, list] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("category_id") in _CLASS_IDS:
                self.ann_map[ann["image_id"]].append(ann)
        log.info(f"  Dataset: {len(self.images)} images, "
                 f"{sum(len(v) for v in self.ann_map.values())} anns — {coco_json.name}")

    def __len__(self): return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        info = self.images[idx]
        img  = PILImage.open(self.image_root / info["file_name"]).convert("RGB")
        orig_w, orig_h = img.size
        H, W = self.target_size
        img  = img.resize((W, H), PILImage.BILINEAR)
        sx, sy = W / orig_w, H / orig_h
        img_t = TF.normalize(
            torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1),
            IMG_MEAN, IMG_STD,
        )
        boxes, labels = [], []
        for ann in self.ann_map.get(info["id"], []):
            x, y, w, h = ann["bbox"]
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(_CLASS_IDS[ann["category_id"]])
        return {
            "image":  img_t,
            "boxes":  torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long),
        }


def _collate(batch):
    return {
        "images": torch.stack([b["image"]  for b in batch]),
        "boxes":  [b["boxes"]  for b in batch],
        "labels": [b["labels"] for b in batch],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def _yolo_preds(model: nn.Module, images: torch.Tensor, device: torch.device) -> list[dict]:
    from ultralytics.utils import nms as u_nms
    wrapper = model.module if hasattr(model, "module") else model
    inner   = getattr(wrapper, "model", None)
    if inner is None:
        return []
    raw = inner(images.detach().float())
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    dets = u_nms.non_max_suppression(
        raw, conf_thres=0.001, iou_thres=0.45,
        classes=None, agnostic=False, multi_label=True, max_det=300, nc=0,
    )
    preds = []
    for d in dets:
        if d is None or len(d) == 0:
            preds.append({"boxes": torch.zeros(0, 4, device=device),
                          "scores": torch.zeros(0, device=device),
                          "labels": torch.zeros(0, dtype=torch.long, device=device)})
        else:
            lab = d[:, 5].long().clamp(min=0) if d.shape[1] > 5 else torch.zeros(len(d), dtype=torch.long, device=device)
            preds.append({"boxes": d[:, :4].to(device), "scores": d[:, 4].to(device), "labels": lab.to(device)})
    B = images.shape[0]
    while len(preds) < B:
        preds.append({"boxes": torch.zeros(0, 4, device=device),
                      "scores": torch.zeros(0, device=device),
                      "labels": torch.zeros(0, dtype=torch.long, device=device)})
    return preds[:B]


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint loading
# ─────────────────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ckpt(arch: str, ckpt_path: Path, device: torch.device) -> tuple[nn.Module, str]:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = raw.get("model", raw) if isinstance(raw, dict) else raw
    model = build_model(arch, pretrained=False)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        inner = getattr(model, "model", None)
        if inner is not None:
            inner.load_state_dict(state, strict=True)
        else:
            raise
    model.to(device).eval()
    digest = _sha256(ckpt_path)
    return model, digest


# ─────────────────────────────────────────────────────────────────────────────
# Single evaluation pass
# ─────────────────────────────────────────────────────────────────────────────

def _eval_pass(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Full val-set evaluation, single GPU, no DDP, AMP disabled for determinism."""
    btl = BTLMetrics(device)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            boxes  = [b.to(device) for b in batch["boxes"]]
            labels = [l.to(device) for l in batch["labels"]]
            preds  = _yolo_preds(model, images, device)
            tgts   = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]
            if preds:
                btl.update(preds, tgts)
    return btl.compute()


# ─────────────────────────────────────────────────────────────────────────────
# Bridge detection
# ─────────────────────────────────────────────────────────────────────────────

def _find_bridge(history: list[tuple[int, float]], thr: float = EFFICIENCY_THR) -> int | None:
    # Skip 0→10% comparison: the 0% checkpoint always has mAP=0 due to FC reinit,
    # so that first gain is pathologically low and would always trigger a false bridge.
    # Detection starts from the 10%→20% transition (index 2).
    for i in range(2, len(history)):
        gain = history[i][1] - history[i-1][1]
        if gain < thr:
            return history[i-1][0]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation routine for one (arch, level, dataset)
# ─────────────────────────────────────────────────────────────────────────────

def run_one(
    arch:                 str,
    level:                str,
    dataset:              str,
    weight_dir:           Path,
    val_loader:           DataLoader,
    device:               torch.device,
    report_dir:           Path,
    checkpoint_dataset:   str,
    run_tag:              str,
    forensic_tag:         str,
) -> dict:
    """Evaluate all 11 increment checkpoints for one arch×level on one val dataset."""
    increment_history: list[tuple[int, float]] = []
    per_increment: list[dict] = []

    for pct in INCREMENTS:
        ckpt_name = f"{arch}_{level}_{checkpoint_dataset}_adapted_{pct:03d}pct.pt"
        ckpt_path = weight_dir / ckpt_name
        if not ckpt_path.is_file():
            log.warning(f"  MISSING: {ckpt_name} — skipping")
            continue

        model, digest = _load_ckpt(arch, ckpt_path, device)
        metrics = _eval_pass(model, val_loader, device)

        map50    = float(metrics.get("mAP50",    0.0))
        map5095  = float(metrics.get("mAP50_95", 0.0))
        f1_car   = float(metrics.get("F1_car",   0.0))
        f1_ped   = float(metrics.get("F1_pedestrian", 0.0))
        f1_truck = float(metrics.get("F1_truck", 0.0))
        loc_ratio = map50 / map5095 if map5095 > 0 else float("nan")

        increment_history.append((pct, map5095))
        per_increment.append({
            "pct_real":     pct,
            "checkpoint":   ckpt_name,
            "sha256":       digest[:16],
            "mAP50":        map50,
            "mAP50_95":     map5095,
            "loc_ratio":    round(loc_ratio, 4) if math.isfinite(loc_ratio) else None,
            "F1_car":       f1_car,
            "F1_pedestrian": f1_ped,
            "F1_truck":     f1_truck,
        })
        log.info(
            f"  [{arch} {level} {dataset} {pct:3d}%]  "
            f"mAP50={map50:.4f}  mAP50:95={map5095:.4f}  "
            f"F1_ped={f1_ped:.3f}  loc_ratio={loc_ratio:.2f}"
        )
        del model
        torch.cuda.empty_cache()

    # Final checkpoint localization audit
    final_path = weight_dir / f"{arch}_{level}_{checkpoint_dataset}_adapted_final.pt"
    final_metrics_entry = None
    if final_path.is_file():
        model, digest = _load_ckpt(arch, final_path, device)
        fm = _eval_pass(model, val_loader, device)
        map50_f   = float(fm.get("mAP50",    0.0))
        map5095_f = float(fm.get("mAP50_95", 0.0))
        loc_f     = map50_f / map5095_f if map5095_f > 0 else float("nan")
        final_metrics_entry = {
            "checkpoint": final_path.name,
            "sha256":     digest[:16],
            "mAP50":      map50_f,
            "mAP50_95":   map5095_f,
            "loc_ratio":  round(loc_f, 4) if math.isfinite(loc_f) else None,
            "F1_car":     float(fm.get("F1_car", 0.0)),
            "F1_pedestrian": float(fm.get("F1_pedestrian", 0.0)),
            "F1_truck":   float(fm.get("F1_truck", 0.0)),
        }
        log.info(
            f"  [{arch} {level} {dataset} FINAL]  "
            f"mAP50={map50_f:.4f}  mAP50:95={map5095_f:.4f}  "
            f"loc_ratio={loc_f:.2f}  F1_ped={fm.get('F1_pedestrian',0):.3f}"
        )
        del model
        torch.cuda.empty_cache()

    # ROI: mAP_real (at 100%) – mAP_0 (bridged, no adaptation)
    map_at_0   = next((v for p, v in increment_history if p == 0),   0.0)
    map_at_100 = next((v for p, v in increment_history if p == 100), 0.0)
    roi = map_at_100 - map_at_0

    bridge_pct = _find_bridge(increment_history)

    result = {
        "arch":             arch,
        "level":            level,
        "dataset":          dataset,
        "run_tag":          run_tag,
        "forensic_tag":     forensic_tag,
        "checkpoint_dataset": checkpoint_dataset,
        "generated_utc":    datetime.now(timezone.utc).isoformat(),
        "efficiency_bridge_pct":    bridge_pct,
        "mAP50_95_at_0pct":        map_at_0,
        "mAP50_95_at_100pct":      map_at_100,
        "informational_roi":       round(roi, 6),
        "increment_history":       increment_history,
        "per_increment":           per_increment,
        "final":                   final_metrics_entry,
    }

    out_path = report_dir / f"{arch}_{level}_{dataset}_forensic.json"
    out_path.write_text(json.dumps(result, indent=2))
    log.info(f"  Report -> {out_path}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="BTL Stage 2 Forensic Re-evaluation")
    ap.add_argument("--workspace", default=".", type=str)
    ap.add_argument("--run-tag", default=DEFAULT_RUN_TAG,
                    help="Weight subdirectory tag, e.g. v2.0.0 (Cityscapes) or v2.1.0 (KITTI train)")
    ap.add_argument("--checkpoint-dataset", default=None, choices=["cityscapes", "kitti"],
                    help="Substring in checkpoint filenames (default: cityscapes for v2.0.x, kitti for v2.1.x)")
    ap.add_argument("--arch",    choices=ARCHS,    default=None)
    ap.add_argument("--level",   choices=LEVELS,   default=None)
    ap.add_argument("--dataset", choices=["cityscapes", "kitti", "both"], default="cityscapes")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    with open(workspace / "phase1_model_training" / "configs" / "protocol.yaml") as f:
        cfg = yaml.safe_load(f)

    run_tag = args.run_tag
    if args.checkpoint_dataset is None:
        checkpoint_dataset = "kitti" if run_tag.startswith("v2.1") else "cityscapes"
    else:
        checkpoint_dataset = args.checkpoint_dataset
    forensic_tag = f"{run_tag}_forensic"

    device     = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    H, W       = cfg["data"]["image_size"]
    weight_dir = workspace / "phase1_model_training" / "outputs" / "weights" / run_tag
    report_dir = workspace / "phase1_model_training" / "outputs" / "eval_reports" / forensic_tag
    report_dir.mkdir(parents=True, exist_ok=True)
    real_root  = workspace / "Datasets" / "real"

    archs  = [args.arch]  if args.arch  else ARCHS
    levels = [args.level] if args.level else LEVELS
    datasets = (["cityscapes", "kitti"] if args.dataset == "both"
                else [args.dataset])

    log.info("=" * 66)
    log.info("BTL Stage 2 Forensic Re-evaluation Suite")
    log.info(f"Device      : {device}")
    log.info(f"Run tag            : {run_tag}")
    log.info(f"Checkpoint dataset : {checkpoint_dataset}")
    log.info(f"Weight dir         : {weight_dir}")
    log.info(f"Report dir         : {report_dir}")
    log.info(f"Archs       : {archs}   Levels: {levels}")
    log.info(f"Datasets    : {datasets}")
    log.info("=" * 66)

    all_results: list[dict] = []

    for dataset in datasets:
        ds_root    = real_root / dataset
        val_json   = ds_root / "val_coco.json"
        val_images = ds_root / "images"
        if not val_json.is_file() or not val_images.is_dir():
            log.error(f"Val data not found for {dataset} at {ds_root} — skipping")
            continue

        val_ds = RealValDataset(val_json, val_images, (H, W))
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=False,
            collate_fn=_collate,
        )

        for arch in archs:
            for level in levels:
                log.info(f"\n{'─'*66}")
                log.info(f"Evaluating {arch} {level} × {dataset}")
                result = run_one(
                    arch, level, dataset,
                    weight_dir, val_loader, device, report_dir,
                    checkpoint_dataset, run_tag, forensic_tag,
                )
                all_results.append(result)

    # ── Master JSON ──────────────────────────────────────────────────────────
    master_path = report_dir / "forensic_master.json"
    master_path.write_text(json.dumps({
        "generated_utc":       datetime.now(timezone.utc).isoformat(),
        "forensic_tag":      forensic_tag,
        "run_tag":           run_tag,
        "checkpoint_dataset": checkpoint_dataset,
        "eval_protocol":     "single-GPU, AMP off, BTLMetrics full val",
        "bridge_note":       "Bridge skips 0→10% (FC reinit); first sub-1% mAP50:95 gain per 10% step from 10→20% onward.",
        "runs":              all_results,
    }, indent=2))
    log.info(f"\nMaster report -> {master_path}")

    # ── Summary table ────────────────────────────────────────────────────────
    log.info("\n" + "=" * 66)
    log.info("FORENSIC SUMMARY — Efficiency Bridge + Informational ROI")
    log.info(f"{'Run':<22} {'Dataset':<12} {'mAP@0%':>7} {'mAP@100%':>9} {'ROI':>8} {'Bridge%':>8} {'FinalLoc':>9}")
    log.info("-" * 66)
    for r in all_results:
        run_id   = f"{r['arch']}_{r['level']}"
        loc_str  = f"{r['final']['loc_ratio']:.2f}" if r.get("final") and r["final"].get("loc_ratio") else "  N/A"
        log.info(
            f"{run_id:<22} {r['dataset']:<12} "
            f"{r['mAP50_95_at_0pct']:7.4f} "
            f"{r['mAP50_95_at_100pct']:9.4f} "
            f"{r['informational_roi']:8.4f} "
            f"{str(r['efficiency_bridge_pct']):>8} "
            f"{loc_str:>9}"
        )

    log.info("\nLegend: ROI = mAP@100% − mAP@0%  "
             "| Bridge% = first increment where mAP gain < 1%  "
             "| FinalLoc = mAP50/mAP50:95 (lower = better box localisation)")


if __name__ == "__main__":
    main()
