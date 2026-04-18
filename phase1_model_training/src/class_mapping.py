"""
Unified 3-class labels for BTL (Car, Pedestrian, Truck).

``unified_id`` order matches training code: 0 = car, 1 = pedestrian, 2 = truck.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

CANONICAL_NAMES = ("Car", "Pedestrian", "Truck")


@dataclass(frozen=True)
class MappedLabel:
    unified_id: int
    unified_name: str


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def map_label(
    dataset_key: str,
    raw: str,
    *,
    drop_misc: bool = True,
) -> Optional[MappedLabel]:
    """
    Map a dataset-native label string to the BTL 3-class taxonomy.

    Parameters
    ----------
    dataset_key:
        ``\"urbansyn\"``, ``\"synscapes\"``, or ``\"realdrivesim\"`` (case-insensitive).
    raw:
        Label or category name as stored in annotations.
    drop_misc:
        If True, return ``None`` for classes outside the three target categories.
    """
    key = _norm(dataset_key).replace("-", "")
    if key == "synscape":
        key = "synscapes"
    s = _norm(raw)

    if key == "urbansyn":
        if s == "car":
            return MappedLabel(0, "Car")
        if s in {"person", "pedestrian", "rider", "motorcycle", "bicycle", "bicyclist", "moped"}:
            return MappedLabel(1, "Pedestrian")
        if s in {"truck", "bus", "heavy_truck", "train"}:
            return MappedLabel(2, "Truck")
        return None if drop_misc else MappedLabel(0, "Car")

    if key in {"synscapes", "realdrivesim"}:
        if s in {"car", "vehicle", "automobile"}:
            return MappedLabel(0, "Car")
        if s in {"pedestrian", "person"}:
            return MappedLabel(1, "Pedestrian")
        if s in {"truck", "bus", "heavy_truck"}:
            return MappedLabel(2, "Truck")
        if s in {"motorcycle", "bicycle", "rider"}:
            return None if drop_misc else MappedLabel(1, "Pedestrian")
        return None if drop_misc else MappedLabel(0, "Car")

    return None if drop_misc else MappedLabel(0, "Car")
