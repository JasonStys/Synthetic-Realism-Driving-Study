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
            "rec_thresholds": None, # YOLO Parity: Use COCO 101-point interpolation
            "class_metrics": True,
            "max_detection_thresholds": [1, 10, 300] # YOLO Parity: 300 detection cap
        }

        # Track A: Full KITTI (Standard) + COCO (0.50:0.95)
        # Using ModuleDict ensures .to(device) propagates correctly in Lightning
        self.standard_tracks = nn.ModuleDict({
            "map_coco": MeanAveragePrecision(**CommonArgs), # COCO Default 0.5:0.05:0.95
            "map_070": MeanAveragePrecision(iou_thresholds=[0.70], **CommonArgs),
            "map_050": MeanAveragePrecision(iou_thresholds=[0.50], **CommonArgs),
            "map_075": MeanAveragePrecision(iou_thresholds=[0.75], **CommonArgs),
        })

        # Track B: Moderate-Only (DISABLED for YOLO Parity Alignment)
        self.moderate_tracks = nn.ModuleDict({})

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
        m75 = self.standard_tracks["map_075"].compute()
        m50 = self.standard_tracks["map_050"].compute()
        
        # [METRIC_DIAGNOSTIC] Transparent Debugging
        # print(f"\n[DEBUG] raw_out keys for map_50: {m50.keys()}")

        def _get_class_ap50(raw_out, idx):
            if "classes" not in raw_out: return 0.0
            cls_t = raw_out["classes"]
            for i, c in enumerate(cls_t):
                if int(c) == idx: return float(raw_out["map_per_class"][i])
            return 0.0

    def compute(self) -> dict[str, float]:
        m_coco = self.standard_tracks["map_coco"].compute()
        m50 = self.standard_tracks["map_050"].compute()
        m75 = self.standard_tracks["map_075"].compute()
        
        # ROOT-CAUSE EXTRACTION FIX: Use native torchmetrics keys
        summary = {
            "classification": {
                "map": float(m_coco.get("map", -1.0)),
                "map_50": float(m50.get("map", -1.0)),
                "map_per_class": m50.get("map_per_class", torch.tensor([])).tolist()
            },
            "regression": {
                "map_75": float(m75.get("map", -1.0)),
            },
            "overall": {
                "map": float(m_coco.get("map", -1.0)),
                "map_50": float(m50.get("map", -1.0)),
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
