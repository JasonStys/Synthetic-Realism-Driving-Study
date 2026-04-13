# -*- coding: utf-8 -*-
"""
btl_stage1_real_val.py — BTL Stage 1: Target-Domain Baseline Evaluation.

Loads a frozen Stage 1 foundation checkpoint and evaluates it on the
standardized validation splits of Cityscapes and KITTI (real-world data)
using the authoritative 3-class BTL taxonomy: Car / Pedestrian / Truck.

Results are logged to the MLflow experiment "Stage1_Real_Baseline" so that
the synthetic-to-real mAP gap is tracked before any Stage 2 adaptation.

Protocol SSOT
-------------
  - 3-class taxonomy enforced (category_id 1=car, 2=pedestrian, 3=truck)
  - Image size: 1024×768 (same as training, per protocol.yaml data.image_size)
  - Level physics: real images use L1 linear exposure pipeline (no sim physics)
  - Detection cap: 300 (matches BTL++ dense urban scene requirement)
  - Val COCO JSON convention: Datasets/real/{dataset}/val_coco.json
  - Image root convention:    Datasets/real/{dataset}/images/

Usage
-----
  # Evaluate frozen yolov8_L1 checkpoint on Cityscapes
  python phase1_model_training/train/btl_stage1_real_val.py \\
      --arch yolov8 \\
      --weights phase1_model_training/outputs/weights/yolov8_L1_foundation.pt \\
      --datasets cityscapes kitti \\
      --workspace .

  # Evaluate all four arches across all three levels in a loop
  for arch in yolov8 yolov10; do
    for level in L1 L2 L3; do
      python ... --arch $arch \\
          --weights phase1_model_training/outputs/weights/${arch}_${level}_foundation.pt \\
          --source-level $level
    done
  done

Outputs
-------
  phase1_model_training/outputs/eval_reports/{arch}_{level}_real_{dataset}_summary.json
  MLflow experiment: Stage1_Real_Baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset

# Allow importing from same directory
sys.path.insert(0, str(Path(__file__).parent))
from metrics import BTLMetrics
from models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# BTL++ Eval constants (mirrors protocol.yaml)
# ---------------------------------------------------------------------------
REAL_VAL_MLFLOW_EXPERIMENT = "Stage1_Real_Baseline"
BTL_AMP                    = True
BTL_BASE_BATCH             = 8
BTL_NUM_WORKERS            = 4

# 3-class taxonomy: category_id → class_idx (same as synthetic COCO JSONs)
_CLASS_IDS = {1: 0, 2: 1, 3: 2}   # 1=car, 2=pedestrian, 3=truck

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Real-world validation dataset (COCO JSON annotations)
# ---------------------------------------------------------------------------

class RealValDataset(Dataset):
    """
    Loads images + COCO-format annotations from a real dataset val split.

    Annotation convention (same as BTL synthetic pipeline):
      category_id 1 = car
      category_id 2 = pedestrian
      category_id 3 = truck

    All other categories in the JSON are silently dropped to enforce the
    authorised 3-class BTL taxonomy.

    val_coco.json path: Datasets/real/{dataset}/val_coco.json
    Image root:         Datasets/real/{dataset}/images/
    """

    def __init__(
        self,
        coco_json: Path,
        image_root: Path,
        target_size: tuple[int, int],
    ) -> None:
        self.target_size = target_size  # (H, W)
        self.image_root  = image_root

        with open(coco_json) as f:
            coco = json.load(f)

        self.images: list[dict] = coco["images"]

        # id → list[annotation]
        self.ann_map: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("category_id") in _CLASS_IDS:
                self.ann_map[ann["image_id"]].append(ann)

        if not self.images:
            raise RuntimeError(f"No images found in {coco_json}")

        log.info(
            f"RealValDataset: {len(self.images)} images, "
            f"{sum(len(v) for v in self.ann_map.values())} valid annotations "
            f"from {coco_json}"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        info = self.images[idx]
        img_path = self.image_root / info["file_name"]

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        H, W = self.target_size
        img = img.resize((W, H), Image.BILINEAR)

        sx = W / orig_w
        sy = H / orig_h

        # L1 linear exposure (real images — no simulation physics)
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_np = np.clip(img_np, 0.0, 1.0)
        img_t  = TF.normalize(
            torch.from_numpy(img_np).permute(2, 0, 1),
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

        boxes_t  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
        labels_t = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long)

        return {
            "image":    img_t,
            "boxes":    boxes_t,
            "labels":   labels_t,
            "image_id": info["id"],
            "file_name": info["file_name"],
        }


def _collate_real(batch: list[dict]) -> dict:
    return {
        "images":     torch.stack([b["image"]     for b in batch]),
        "boxes":      [b["boxes"]   for b in batch],
        "labels":     [b["labels"]  for b in batch],
        "image_ids":  [b["image_id"] for b in batch],
        "file_names": [b["file_name"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Inference helpers (arch-generic NMS path)
# ---------------------------------------------------------------------------

def _yolo_val_preds_nms(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> list[dict]:
    """
    Run YOLO inner DetectionModel + NMS on a batch of ImageNet-normalised tensors.
    Returns torchmetrics-style dicts: {boxes, scores, labels}.
    """
    from ultralytics.utils import nms as u_nms

    wrapper = model.module if hasattr(model, "module") else model
    inner   = getattr(wrapper, "model", None)
    if inner is None:
        return []

    imgs = images.detach().float()
    raw  = inner(imgs)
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
                "boxes":  torch.zeros(0, 4, device=device),
                "scores": torch.zeros(0,    device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            })
        else:
            lab = d[:, 5].long().clamp(min=0) if d.shape[1] > 5 else torch.zeros(
                len(d), dtype=torch.long, device=device
            )
            preds.append({
                "boxes":  d[:, :4].to(device),
                "scores": d[:, 4].to(device),
                "labels": lab.to(device),
            })
    B = images.shape[0]
    while len(preds) < B:
        preds.append({
            "boxes":  torch.zeros(0, 4, device=device),
            "scores": torch.zeros(0,    device=device),
            "labels": torch.zeros(0, dtype=torch.long, device=device),
        })
    return preds[:B]


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _load_checkpoint(arch: str, weights: Path, device: torch.device) -> nn.Module:
    model = build_model(arch, pretrained=False)
    raw   = torch.load(weights, map_location=device, weights_only=False)
    state = raw.get("model", raw) if isinstance(raw, dict) else raw
    # Handle _UltralyticsWrapper: inner model lives at model.model
    wrapper = model
    try:
        wrapper.load_state_dict(state)
    except RuntimeError:
        # Try loading into the inner model directly (saved via save_weights())
        inner = getattr(model, "model", None)
        if inner is not None:
            inner.load_state_dict(state)
        else:
            raise
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Single-dataset evaluation pass
# ---------------------------------------------------------------------------

def evaluate_dataset(
    model:    nn.Module,
    loader:   DataLoader,
    device:   torch.device,
) -> tuple[dict[str, float], list[dict]]:
    """
    Evaluate model on one real dataset split.

    Returns:
        metrics_dict : BTLMetrics result (mAP50, mAP50_95, per-class AP50/F1)
        per_image_rows : list of per-image prediction records
    """
    btl_metrics = BTLMetrics(device)
    per_image_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            images   = batch["images"].to(device, non_blocking=True)
            boxes    = [b.to(device) for b in batch["boxes"]]
            labels   = [l.to(device) for l in batch["labels"]]
            img_ids  = batch["image_ids"]
            filenames = batch["file_names"]

            with autocast(enabled=BTL_AMP):
                preds = _yolo_val_preds_nms(model, images, device)

            tgts = [{"boxes": b, "labels": l} for b, l in zip(boxes, labels)]
            if preds:
                btl_metrics.update(preds, tgts)

            for i, (pr, img_id, fname) in enumerate(zip(preds, img_ids, filenames)):
                gt_b = boxes[i]  if i < len(boxes)  else torch.zeros(0, 4)
                gt_l = labels[i] if i < len(labels) else torch.zeros(0, dtype=torch.long)
                per_image_rows.append({
                    "image_id":        img_id,
                    "file_name":       fname,
                    "gt_boxes_xyxy":   gt_b.detach().cpu().tolist(),
                    "gt_labels":       gt_l.detach().cpu().tolist(),
                    "pred_boxes_xyxy": pr.get("boxes",  torch.zeros(0, 4)).detach().cpu().tolist(),
                    "pred_scores":     pr.get("scores", torch.zeros(0)).detach().cpu().tolist(),
                    "pred_labels":     pr.get("labels", torch.zeros(0, dtype=torch.long)).detach().cpu().tolist(),
                })

    return btl_metrics.compute(), per_image_rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_protocol(workspace: Path) -> dict:
    cfg_path = workspace / "phase1_model_training" / "configs" / "protocol.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(workspace: Path, path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if p.is_file():
        return p.resolve()
    for c in [(workspace / path_str).resolve(), p.resolve()]:
        if c.is_file():
            return c
    return p.resolve()


def _write_summary_json(
    path: Path,
    *,
    arch: str,
    source_level: str,
    dataset: str,
    weights_path: str,
    weights_sha256: str,
    metrics: dict[str, float],
    per_image_count: int,
    image_size: list[int],
) -> None:
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "arch":          arch,
        "source_level":  source_level,
        "dataset":       dataset,
        "weights":       weights_path,
        "weights_sha256": weights_sha256,
        "image_size":    image_size,
        "per_image_count": per_image_count,
        "metrics":       metrics,
        "protocol": {
            "experiment": REAL_VAL_MLFLOW_EXPERIMENT,
            "taxonomy":   "car/pedestrian/truck (3-class BTL)",
            "det_cap":    300,
            "amp":        BTL_AMP,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    log.info(f"  summary JSON -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="BTL Stage 1 Real-World Baseline Evaluation"
    )
    ap.add_argument("--arch",   required=True, choices=["yolov8", "yolov10"],
                    help="Architecture of the loaded checkpoint")
    ap.add_argument("--weights", required=True,
                    help="Path to foundation .pt checkpoint")
    ap.add_argument("--source-level", default="unknown",
                    choices=["L1", "L2", "L3", "unknown"],
                    help="Synthetic level this checkpoint was trained on (for labelling)")
    ap.add_argument("--datasets", nargs="+", default=["cityscapes", "kitti"],
                    choices=["cityscapes", "kitti", "bdd100k"],
                    help="Real datasets to evaluate on")
    ap.add_argument("--workspace", default=".", help="Repo root")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--batch-size", type=int, default=BTL_BASE_BATCH)
    ap.add_argument("--num-workers", type=int, default=BTL_NUM_WORKERS)
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    cfg       = load_protocol(workspace)
    H, W      = cfg["data"]["image_size"]   # 768, 1024

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    wpath = _resolve(workspace, args.weights)
    if not wpath.is_file():
        log.error(f"Weights not found: {args.weights}")
        return
    weights_hash = _sha256(wpath)

    log.info(f"{'='*64}")
    log.info(f"BTL Stage 1 Real Baseline  |  {args.arch}_{args.source_level}  |  device={device}")
    log.info(f"Checkpoint: {wpath.name}  sha256={weights_hash[:12]}...")
    log.info(f"Datasets: {args.datasets}")
    log.info(f"{'='*64}")

    model = _load_checkpoint(args.arch, wpath, device)
    model.eval()

    # MLflow
    mlflow_run = None
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow_dir = workspace / "mlflow"
            mlflow_dir.mkdir(exist_ok=True)
            mlflow.set_tracking_uri(f"file://{mlflow_dir}")
            mlflow.set_experiment(REAL_VAL_MLFLOW_EXPERIMENT)
            run_name = f"{args.arch}_{args.source_level}_real"
            mlflow.start_run(run_name=run_name)
            mlflow.log_params({
                "arch":         args.arch,
                "source_level": args.source_level,
                "weights":      wpath.name,
                "image_size":   str([H, W]),
                "det_cap":      300,
                "datasets":     str(args.datasets),
            })
            mlflow_run = mlflow
            log.info(f"MLflow run started: {run_name}")
        except Exception as e:
            log.warning(f"MLflow init failed (non-fatal): {e}")

    eval_dir = workspace / "phase1_model_training" / "outputs" / "eval_reports"
    eval_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, dict] = {}

    for dataset in args.datasets:
        data_root  = workspace / cfg["stage2"]["data_root"] / dataset
        coco_json  = data_root / "val_coco.json"
        image_root = data_root / "images"

        if not coco_json.is_file():
            log.warning(
                f"[{dataset}] val_coco.json not found at {coco_json} — skipping. "
                f"Generate with: scripts/prepare_real_val_coco.py --dataset {dataset}"
            )
            continue
        if not image_root.is_dir():
            log.warning(f"[{dataset}] image root not found at {image_root} — skipping")
            continue

        log.info(f"[{dataset}] Loading val split from {coco_json}")

        ds = RealValDataset(coco_json, image_root, target_size=(H, W))
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=_collate_real,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            persistent_workers=args.num_workers > 0,
        )

        log.info(f"[{dataset}] Running inference on {len(ds)} images ...")
        metrics, per_image_rows = evaluate_dataset(model, loader, device)

        log.info(
            f"[{dataset}] mAP50={metrics['mAP50']:.3f}  "
            f"mAP50_95={metrics['mAP50_95']:.3f}  "
            f"F1_ped={metrics.get('F1_pedestrian', 0):.3f}"
        )
        all_metrics[dataset] = metrics

        # Write per-run summary JSON
        run_tag  = f"{args.arch}_{args.source_level}"
        summary_path = eval_dir / f"{run_tag}_real_{dataset}_summary.json"
        per_image_path = eval_dir / f"{run_tag}_real_{dataset}_per_image.json"

        _write_summary_json(
            summary_path,
            arch=args.arch,
            source_level=args.source_level,
            dataset=dataset,
            weights_path=str(wpath),
            weights_sha256=weights_hash,
            metrics=metrics,
            per_image_count=len(per_image_rows),
            image_size=[H, W],
        )

        per_image_path.parent.mkdir(parents=True, exist_ok=True)
        per_image_path.write_text(json.dumps({
            "run_tag":    run_tag,
            "dataset":    dataset,
            "per_image":  per_image_rows,
        }, indent=2, default=str))
        log.info(f"  per-image JSON -> {per_image_path} ({len(per_image_rows)} images)")

        # MLflow: log per-dataset metrics with dataset prefix
        if mlflow_run:
            try:
                prefixed = {f"{dataset}/{k}": v for k, v in metrics.items()}
                mlflow_run.log_metrics(prefixed)
                mlflow_run.log_artifact(str(summary_path))
            except Exception as e:
                log.warning(f"MLflow metric logging failed: {e}")

    # Summary across all datasets
    if all_metrics:
        log.info(f"\n{'='*64}")
        log.info("REAL-WORLD BASELINE SUMMARY")
        log.info(f"{'='*64}")
        log.info(f"  Checkpoint: {args.arch}_{args.source_level}  ({wpath.name})")
        for ds_name, m in all_metrics.items():
            log.info(
                f"  {ds_name:<16} mAP50={m['mAP50']:.3f}  "
                f"mAP50_95={m['mAP50_95']:.3f}  "
                f"F1_ped={m.get('F1_pedestrian', 0):.3f}  "
                f"pivot={'PASS' if m.get('pedestrian_pivot_ok') else 'FAIL'}"
            )
        log.info(f"{'='*64}")

    if mlflow_run:
        try:
            mlflow_run.end_run()
        except Exception:
            pass

    log.info("[DONE] real baseline evaluation complete")


if __name__ == "__main__":
    main()
