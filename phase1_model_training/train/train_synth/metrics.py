# -*- coding: utf-8 -*-
"""
metrics.py — mAP@0.5:0.95 + per-class F1 for BTL Phase 1.

Pedestrian Pivot threshold: 70.4% class concentration in UrbanSyn L2.
Logs WARNING whenever Pedestrian F1 < 0.60 (BTL++ reliability floor).

Added tracking of training_time_s and gpu_hours_total.
"""

from __future__ import annotations

import logging
import time

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

log = logging.getLogger(__name__)

CLASS_NAMES      = ["car", "pedestrian", "truck"]
PEDESTRIAN_IDX   = 1
PEDESTRIAN_PIVOT = 0.60   # BTL++ reliability floor


class BTLMetrics:
    def __init__(self, device: torch.device, num_gpus: int = 1):
        self.device = device
        self.num_gpus = num_gpus
        self.map_metric = MeanAveragePrecision(
            iou_type="bbox",
            iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
            class_metrics=True,
        ).to(device)
        self._start_time = None

    def start_timer(self):
        self._start_time = time.perf_counter()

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
        per_ar = raw.get("mar_100_per_class", torch.zeros(len(CLASS_NAMES)))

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

        # Time metrics
        if self._start_time is not None:
            training_time_s = time.perf_counter() - self._start_time
            result["training_time_s"] = training_time_s
            result["gpu_hours_total"] = (training_time_s / 3600.0) * self.num_gpus
        else:
            result["training_time_s"] = 0.0
            result["gpu_hours_total"] = 0.0

        return result

    def reset(self):
        self.map_metric.reset()
