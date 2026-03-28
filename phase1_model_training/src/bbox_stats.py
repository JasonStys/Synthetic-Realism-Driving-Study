"""
Bounding-box statistics for scale-alignment checks (BTL median area ~3632 px²).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np


@dataclass
class BBoxRecord:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area_px2(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def parse_kitti_label_line(line: str) -> Optional[Tuple[str, BBoxRecord]]:
    """
    KITTI detection line: type truncated occluded alpha x1 y1 x2 y2 ...
    """
    parts = line.strip().split()
    if len(parts) < 6:
        return None
    cls = parts[0]
    try:
        x1, y1, x2, y2 = map(float, parts[4:8])
    except (ValueError, IndexError):
        return None
    return cls, BBoxRecord(x1, y1, x2, y2)


def areas_from_kitti_label_file(path: Path) -> List[float]:
    areas: List[float] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        parsed = parse_kitti_label_line(line)
        if parsed is None:
            continue
        _, box = parsed
        areas.append(box.area_px2)
    return areas


def median_bbox_area_from_labels(
    label_paths: Iterable[Path],
    *,
    max_files: Optional[int] = None,
) -> float:
    """Median of per-box areas across all label files."""
    all_areas: List[float] = []
    n = 0
    for p in label_paths:
        if n is not None and max_files is not None and n >= max_files:
            break
        if not p.is_file():
            continue
        all_areas.extend(areas_from_kitti_label_file(p))
        n += 1
    if not all_areas:
        return float("nan")
    return float(np.median(np.asarray(all_areas, dtype=np.float64)))


def report_scale_alignment(
    median_area: float,
    target: float = 3632.0,
    tolerance_pct: float = 15.0,
) -> dict:
    """Return dict with pass/fail for logging."""
    if not np.isfinite(median_area) or median_area <= 0:
        return {
            "median_bbox_area_px2": median_area,
            "target_px2": target,
            "pass": False,
            "reason": "invalid or empty",
        }
    lo = target * (1 - tolerance_pct / 100.0)
    hi = target * (1 + tolerance_pct / 100.0)
    ok = lo <= median_area <= hi
    return {
        "median_bbox_area_px2": median_area,
        "target_px2": target,
        "band": [lo, hi],
        "pass": ok,
    }
