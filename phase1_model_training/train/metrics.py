# -*- coding: utf-8 -*-
"""
metrics.py — mAP@0.5:0.95 + per-class F1 for BTL Phase 1.

Pedestrian Pivot threshold: 70.4% class concentration in UrbanSyn L2.
Logs WARNING whenever Pedestrian F1 < 0.60 (BTL++ reliability floor).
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


def _sanitize_map5095(raw: dict, map50: float) -> float:
    """
    Mean AP @ IoU 0.50:0.95 (torchmetrics ``map``).

    Torchmetrics returns **-1** when mAP is undefined (degenerate val slice).
    Fall back to the mean of non-negative ``map_per_class``, then mAP@0.5, then 0.
    """
    v = _to_float(raw.get("map"), float("nan"))
    if math.isfinite(v) and v >= 0:
        return float(v)
    mpc = raw.get("map_per_class")
    if mpc is not None and isinstance(mpc, torch.Tensor) and mpc.numel() > 0:
        clean = mpc[~torch.isnan(mpc) & (mpc >= 0)]
        if clean.numel() > 0:
            return float(clean.mean().item())
    if math.isfinite(map50) and map50 >= 0:
        return float(map50)
    return 0.0


class BTLMetrics:
    def __init__(self, device: torch.device):
        self.device = device
        self.map_metric = MeanAveragePrecision(
            iou_type="bbox",
            iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
            class_metrics=True,
            max_detection_thresholds=[1, 10, 300],  # BTL++ dense urban scenes (default 100 silently drops dets)
        ).to(device)

    def update(self, preds: list[dict], targets: list[dict]):
        """
        preds:   [{"boxes": Tensor[N,4], "scores": Tensor[N], "labels": Tensor[N]}]
        targets: [{"boxes": Tensor[N,4], "labels": Tensor[N]}]
        """
        self.map_metric.update(preds, targets)

    def compute(self) -> dict[str, float]:
        raw = self.map_metric.compute()

        map50 = _to_float(raw.get("map_50"), 0.0)
        if not math.isfinite(map50) or map50 < 0:
            map50 = 0.0
        map5095 = _sanitize_map5095(raw, map50)

        result: dict[str, float] = {
            "mAP50":    map50,
            "mAP50_95": map5095,
        }

        # Per-class AP (map_per_class @ 0.5:0.95) + recall -> F1
        per_ap = raw.get("map_per_class", torch.zeros(len(CLASS_NAMES)))
        per_ar = raw.get("mar_300_per_class", raw.get("mar_100_per_class", torch.zeros(len(CLASS_NAMES))))

        for i, name in enumerate(CLASS_NAMES):
            ap = float(per_ap[i]) if i < len(per_ap) else 0.0
            if not math.isfinite(ap) or ap < 0:
                ap = 0.0
            ar = float(per_ar[i]) if i < len(per_ar) else 0.0
            if not math.isfinite(ar) or ar < 0:
                ar = 0.0
            f1 = 2 * ap * ar / (ap + ar + 1e-6)
            if math.isfinite(f1):
                f1 = min(1.0, max(0.0, f1))
            else:
                f1 = 0.0
            result[f"AP50_{name}"] = ap
            result[f"F1_{name}"] = f1

        # Pedestrian Pivot alert
        ped_f1 = result.get("F1_pedestrian", 0.0)
        if ped_f1 < PEDESTRIAN_PIVOT:
            log.warning(
                f"[PEDESTRIAN PIVOT] F1={ped_f1:.3f} < {PEDESTRIAN_PIVOT:.2f} "
                f"— below BTL++ reliability floor"
            )
        result["pedestrian_pivot_ok"] = float(ped_f1 >= PEDESTRIAN_PIVOT)

        return result

    def reset(self):
        self.map_metric.reset()
