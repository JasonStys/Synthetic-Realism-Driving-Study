# -*- coding: utf-8 -*-
"""
metrics.py — mAP@0.5:0.95 + per-class F1 for BTL Phase 1.

Pedestrian Pivot threshold: 70.4% class concentration in UrbanSyn L2.
Logs WARNING whenever Pedestrian F1 < 0.60 (BTL++ reliability floor).
"""

from __future__ import annotations

import logging

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

log = logging.getLogger(__name__)

CLASS_NAMES      = ["car", "pedestrian", "truck"]
PEDESTRIAN_IDX   = 1
PEDESTRIAN_PIVOT = 0.60   # BTL++ reliability floor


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

        result: dict[str, float] = {
            "mAP50":    float(raw.get("map_50",  0.0)),
            "mAP50_95": float(raw.get("map",     0.0)),
        }

        # Per-class AP50 + F1
        per_ap = raw.get("map_per_class",  torch.zeros(len(CLASS_NAMES)))
        per_ar = raw.get("mar_300_per_class", raw.get("mar_100_per_class", torch.zeros(len(CLASS_NAMES))))

        for i, name in enumerate(CLASS_NAMES):
            ap  = float(per_ap[i]) if i < len(per_ap) else 0.0
            ar  = float(per_ar[i]) if i < len(per_ar) else 0.0
            f1  = 2 * ap * ar / (ap + ar + 1e-6)
            result[f"AP50_{name}"] = ap
            result[f"F1_{name}"]   = f1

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
