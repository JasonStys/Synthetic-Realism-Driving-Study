"""
Bias-resistant BTL detection metrics: per-class F1 and mAP (COCO-style).

Use these instead of single-number classification accuracy when reporting L1/L2/L3 —
especially UrbanSyn (L2), which is pedestrian-heavy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def f1_from_counts(tp: float, fp: float, fn: float, eps: float = 1e-12) -> float:
    """Per-class F1 from confusion-style counts."""
    prec = tp / max(tp + fp, eps)
    rec = tp / max(tp + fn, eps)
    if prec + rec < eps:
        return 0.0
    return float(2.0 * prec * rec / max(prec + rec, eps))


@dataclass
class BTLDetectionMetrics:
    """Standardized logging payload for papers and `EpochLog.extras`."""

    mAP50: float = 0.0
    mAP50_95: float = 0.0
    AP50_car: float = 0.0
    AP50_ped: float = 0.0
    AP50_truck: float = 0.0
    AP50_95_car: float = 0.0
    AP50_95_ped: float = 0.0
    AP50_95_truck: float = 0.0
    F1_car: float = 0.0
    F1_ped: float = 0.0
    F1_truck: float = 0.0
    macro_F1: float = 0.0

    def to_json_dict(self) -> Dict[str, Any]:
        return {k: float(v) for k, v in self.__dict__.items()}


def macro_f1_from_per_class(f1s: Sequence[float]) -> float:
    a = np.asarray(f1s, dtype=np.float64)
    if a.size == 0:
        return 0.0
    return float(np.mean(a))


def extract_ultralytics_val_metrics(val_results: Any) -> BTLDetectionMetrics:
    """
    Map Ultralytics ``Validator`` / results to :class:`BTLDetectionMetrics`.

    Uses ``box.map50``, ``box.map`` (mAP50-95), and ``box.maps`` (per-class AP at 0.5:0.95).
    """
    m = BTLDetectionMetrics()
    box = getattr(val_results, "box", None)
    if box is None:
        return m

    m.mAP50 = float(getattr(box, "map50", 0.0) or 0.0)
    m.mAP50_95 = float(getattr(box, "map", 0.0) or 0.0)

    maps = getattr(box, "maps", None)
    if maps is not None and len(maps) >= 3:
        m.AP50_95_car = float(maps[0])
        m.AP50_95_ped = float(maps[1])
        m.AP50_95_truck = float(maps[2])

    maps50 = getattr(box, "maps50", None)
    if maps50 is not None and len(maps50) >= 3:
        m.AP50_car = float(maps50[0])
        m.AP50_ped = float(maps50[1])
        m.AP50_truck = float(maps50[2])

    return m


def per_class_f1_from_det_counts(
    tp: Sequence[float],
    fp: Sequence[float],
    fn: Sequence[float],
) -> tuple[List[float], float]:
    """Return ([F1_car, F1_ped, F1_truck], macro_F1)."""
    f1s = [f1_from_counts(float(tp[i]), float(fp[i]), float(fn[i])) for i in range(min(3, len(tp), len(fp), len(fn)))]
    while len(f1s) < 3:
        f1s.append(0.0)
    return f1s[:3], macro_f1_from_per_class(f1s[:3])
