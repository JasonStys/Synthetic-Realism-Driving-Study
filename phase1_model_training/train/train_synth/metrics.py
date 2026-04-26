# -*- coding: utf-8 -*-
"""
metrics.py — mAP@0.5:0.95 + per-class F1 for BTL Phase 1.

Standardized for PyTorch Lightning integration.
"""

from __future__ import annotations

import logging
import time

import torch
import torch.nn as nn
from torchmetrics.detection.mean_ap import MeanAveragePrecision

log = logging.getLogger(__name__)

CLASS_NAMES      = ["car", "pedestrian", "truck"]
PEDESTRIAN_IDX   = 1

class BTLMetrics(nn.Module):
    def __init__(self, num_gpus: int = 1):
        super().__init__()
        self.num_gpus = num_gpus
        # KITTI Formal Specification: 40-point interpolation curve
        kitti_rec_thresholds = [i / 40.0 for i in range(1, 41)]

        CommonArgs = {
            "iou_type": "bbox", 
            "rec_thresholds": kitti_rec_thresholds, 
            "class_metrics": True
        }

        # Track A: Full KITTI (Standard) + COCO (0.50:0.95)
        # Using ModuleDict ensures .to(device) propagates correctly in Lightning
        self.standard_tracks = nn.ModuleDict({
            "map_coco": MeanAveragePrecision(**CommonArgs), # COCO Default 0.5:0.05:0.95
            "map_070": MeanAveragePrecision(iou_thresholds=[0.70], **CommonArgs),
            "map_060": MeanAveragePrecision(iou_thresholds=[0.60], **CommonArgs),
            "map_050": MeanAveragePrecision(iou_thresholds=[0.50], **CommonArgs),
        })

        # Track B: Moderate-Only
        self.moderate_tracks = nn.ModuleDict({
            "mod_070": MeanAveragePrecision(iou_thresholds=[0.70], **CommonArgs),
            "mod_060": MeanAveragePrecision(iou_thresholds=[0.60], **CommonArgs),
            "mod_050": MeanAveragePrecision(iou_thresholds=[0.50], **CommonArgs),
        })

        self._start_time = None
        self._logged_classes = False

    def start_timer(self):
        self._start_time = time.perf_counter()

    def update(self, preds: list[dict], targets: list[dict]):
        for m in self.standard_tracks.values():
            m.update(preds, targets)

        # Moderate Track Filtering
        mod_targets, mod_preds = [], []
        for p, t in zip(preds, targets):
            occ = t.get("occlusions", torch.zeros_like(t["labels"]))
            trunc = t.get("truncations", torch.zeros_like(t["labels"], dtype=torch.float32))
            mask = (occ <= 1) & (trunc <= 0.3)
            if mask.any():
                mod_targets.append({"boxes": t["boxes"][mask], "labels": t["labels"][mask]})
                mod_preds.append(p)

        if mod_targets:
            for m in self.moderate_tracks.values():
                m.update(mod_preds, mod_targets)

    def compute(self) -> dict[str, float]:
        m_coco = self.standard_tracks["map_coco"].compute()
        m70 = self.standard_tracks["map_070"].compute()
        m60 = self.standard_tracks["map_060"].compute()
        m50 = self.standard_tracks["map_050"].compute()

        if not self._logged_classes:
            self._logged_classes = True
            log.info(f"[METRIC_DIAGNOSTIC] TorchMetrics saw classes: {m70.get('classes', 'N/A')}")

        def _get_class_stich(raw_out, idx):
            if "classes" not in raw_out: return 0.0
            cls_t = raw_out["classes"]
            for i, c in enumerate(cls_t):
                if int(c) == idx: return float(raw_out["map_per_class"][i])
            return 0.0

        def _get_ar_stich(raw_out, idx):
            if "classes" not in raw_out: return 0.0
            cls_t = raw_out["classes"]
            for i, c in enumerate(cls_t):
                if int(c) == idx: return float(raw_out["mar_100_per_class"][i])
            return 0.0

        result: dict[str, float] = {}
        valid_aps = []

        for idx, name in enumerate(CLASS_NAMES, start=1):
            ap = _get_class_stich(m50, idx)
            ar = _get_ar_stich(m50, idx)
            ap70 = _get_class_stich(m70, idx)
            f1 = 2 * ap * ar / (ap + ar + 1e-6)
            result[f"AP50_{name}"] = ap
            result[f"AP70_{name}"] = ap70
            result[f"F1_{name}"] = f1
            valid_aps.append(ap)

        result["mAP_50_95"] = max(0.0, float(m_coco["map"]))
        result["mAP50"] = max(0.0, float(m50["map"]))
        result["mAP60"] = max(0.0, float(m60["map"]))
        result["mAP70"] = max(0.0, float(m70["map"]))
        result["mAP_75"] = max(0.0, float(m_coco.get("map_75", 0.0)))
        result["mAP_small"] = max(0.0, float(m_coco.get("map_small", -1.0)))
        result["mAP_medium"] = max(0.0, float(m_coco.get("map_medium", -1.0)))
        result["mAP_large"] = max(0.0, float(m_coco.get("map_large", -1.0)))
        result["mAP_KITTI_STRICT"] = max(0.0, sum(valid_aps) / len(valid_aps)) if valid_aps else 0.0

        # Moderate Track
        mod70 = self.moderate_tracks["mod_070"].compute()
        mod60 = self.moderate_tracks["mod_060"].compute()
        mod50 = self.moderate_tracks["mod_050"].compute()

        result["mAP50_moderate"] = max(0.0, float(mod50["map"]))
        result["mAP70_moderate"] = max(0.0, float(mod70["map"]))
        
        valid_aps_mod = []
        for idx, name in enumerate(CLASS_NAMES, start=1):
            ap = _get_class_stich(mod50, idx)
            valid_aps_mod.append(ap)
        result["mAP_KITTI_MODERATE_STRICT"] = max(0.0, sum(valid_aps_mod) / len(valid_aps_mod)) if valid_aps_mod else 0.0

        # Group metrics into categories
        summary = {
            "classification": {
                "mAP_50_95": result["mAP_50_95"],
                "mAP50": result["mAP50"],
                "mAP50_moderate": result["mAP50_moderate"],
                "mAP_75": result["mAP_75"],
                "mAP_small": result["mAP_small"],
                "mAP_medium": result["mAP_medium"],
                "mAP_large": result["mAP_large"],
                **{f"AP50_{name}": result[f"AP50_{name}"] for name in CLASS_NAMES},
                **{f"AP70_{name}": result[f"AP70_{name}"] for name in CLASS_NAMES},
                **{f"F1_{name}": result[f"F1_{name}"] for name in CLASS_NAMES},
            },
            "regression": {
                "mAP70": result["mAP70"],
                "mAP70_moderate": result["mAP70_moderate"],
                "mAP60": result["mAP60"],
            },
            "overall": {
                "mAP_KITTI_STRICT": result["mAP_KITTI_STRICT"],
                "mAP_KITTI_MODERATE_STRICT": result["mAP_KITTI_MODERATE_STRICT"],
            }
        }

        if self._start_time:
            dt = time.perf_counter() - self._start_time
            summary["overall"]["training_time_s"] = dt
            summary["overall"]["gpu_hours_total"] = (dt / 3600.0) * self.num_gpus

        return summary

    def reset(self):
        for m in list(self.standard_tracks.values()) + list(self.moderate_tracks.values()):
            m.reset()
