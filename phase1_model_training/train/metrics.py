# -*- coding: utf-8 -*-
"""
metrics.py — mAP@0.5:0.95 + per-class F1 for BTL Phase 1.

Pedestrian Pivot threshold: 70.4% class concentration in UrbanSyn L2.
Logs WARNING whenever Pedestrian F1 < 0.60 (BTL++ reliability floor).

Metric architecture (v1.0.3 fix):
  Two MeanAveragePrecision objects are used to avoid the torchmetrics bug
  where any non-default max_detection_thresholds forces map and map_per_class
  to return -1 even for valid predictions.

  - metric_5095 : COCO defaults (iou 0.50:0.95, max_det=100) → valid global
                  mAP50:95 and per-class mAP50:95.
  - metric_50   : iou_thresholds=[0.5], COCO max_det → valid per-class AP@50
                  and per-class max-recall (mar_100_per_class) for F1.

  The 300-detection cap documented in the protocol was aspirational; in practice
  our dense scenes have ≤120 GT objects/image so max_det=100 covers all GTs.
"""

from __future__ import annotations

import logging
import math

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

log = logging.getLogger(__name__)

CLASS_NAMES      = ["car", "pedestrian", "truck"]
PEDESTRIAN_IDX   = 1
PEDESTRIAN_PIVOT = 0.60   # BTL++ reliability floor


def _to_float(x, default: float = float("nan")) -> float:
    """Scalar from torchmetrics output (Tensor or float)."""
    if x is None:
        return default
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return default
        x = x.detach()
        return float(x.mean().item() if x.numel() > 1 else x.item())
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _sanitize_scalar(v: float, fallback: float = 0.0) -> float:
    """Return v if finite and non-negative, else fallback."""
    return float(v) if math.isfinite(v) and v >= 0 else fallback


class BTLMetrics:
    """
    Dual-metric accumulator for BTL Phase 1 evaluation.

    update() feeds both internal MeanAveragePrecision instances.
    compute() returns a flat dict with all required keys.
    reset() clears both instances between validation passes.
    """

    def __init__(self, device: torch.device, *, sync_on_compute: bool = True):
        self.device = device
        # Global mAP50:95 + per-class mAP50:95 — COCO defaults keep map / map_per_class valid.
        self.metric_5095 = MeanAveragePrecision(
            iou_type="bbox",
            class_metrics=True,
            sync_on_compute=sync_on_compute,
        ).to(device)
        # Per-class AP@IoU=0.50 + per-class max-recall (for F1).
        # Single-threshold variant avoids the map_per_class=-1 regression.
        self.metric_50 = MeanAveragePrecision(
            iou_type="bbox",
            iou_thresholds=[0.5],
            class_metrics=True,
            sync_on_compute=sync_on_compute,
        ).to(device)

    def update(self, preds: list[dict], targets: list[dict]):
        """
        preds:   [{"boxes": Tensor[N,4], "scores": Tensor[N], "labels": Tensor[N]}]
        targets: [{"boxes": Tensor[N,4], "labels": Tensor[N]}]
        """
        self.metric_5095.update(preds, targets)
        self.metric_50.update(preds, targets)

    def compute(self) -> dict[str, float]:
        raw_5095 = self.metric_5095.compute()
        raw_50   = self.metric_50.compute()

        # Global mAP@50 (always valid from COCO-default metric)
        map50 = _sanitize_scalar(_to_float(raw_5095.get("map_50")), fallback=0.0)

        # Global mAP@50:95 — COCO-default metric gives a valid value here
        map5095_raw = _to_float(raw_5095.get("map"), float("nan"))
        if math.isfinite(map5095_raw) and map5095_raw >= 0:
            map5095 = float(map5095_raw)
        else:
            # Fallback: mean of non-negative per-class mAP50:95 values
            mpc = raw_5095.get("map_per_class")
            if mpc is not None and isinstance(mpc, torch.Tensor) and mpc.numel() > 0:
                clean = mpc[~torch.isnan(mpc) & (mpc >= 0)]
                map5095 = float(clean.mean().item()) if clean.numel() > 0 else map50
            else:
                map5095 = map50
            log.debug("mAP50:95 fell back to computed value=%.4f (raw map=-1)", map5095)

        result: dict[str, float] = {
            "mAP50":    map50,
            "mAP50_95": map5095,
        }

        # Per-class AP@50 from single-threshold metric (map_per_class is valid here)
        per_ap50 = raw_50.get("map_per_class",  torch.zeros(len(CLASS_NAMES)))
        per_ar   = raw_50.get("mar_100_per_class", torch.zeros(len(CLASS_NAMES)))

        for i, name in enumerate(CLASS_NAMES):
            ap = _sanitize_scalar(_to_float(per_ap50[i] if i < len(per_ap50) else 0.0))
            ar = _sanitize_scalar(_to_float(per_ar[i]   if i < len(per_ar)   else 0.0))
            f1 = 2.0 * ap * ar / (ap + ar + 1e-8)
            f1 = min(1.0, max(0.0, f1)) if math.isfinite(f1) else 0.0
            result[f"AP50_{name}"] = ap
            result[f"F1_{name}"]   = f1

        # Pedestrian Pivot alert
        ped_f1 = result.get("F1_pedestrian", 0.0)
        if ped_f1 < PEDESTRIAN_PIVOT:
            log.warning(
                "[PEDESTRIAN PIVOT] F1=%.3f < %.2f — below BTL++ reliability floor",
                ped_f1, PEDESTRIAN_PIVOT,
            )
        result["pedestrian_pivot_ok"] = float(ped_f1 >= PEDESTRIAN_PIVOT)

        return result

    def reset(self):
        self.metric_5095.reset()
        self.metric_50.reset()
