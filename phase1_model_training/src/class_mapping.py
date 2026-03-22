"""
Unified 3-class mapping for BTL experiments: Car, Pedestrian, Truck.

Dataset-specific label strings → canonical names and class IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Mapping, Optional


class UnifiedClass(IntEnum):
    CAR = 0
    PEDESTRIAN = 1
    TRUCK = 2


CANONICAL_NAMES = ("Car", "Pedestrian", "Truck")


def normalize_class_name(name: str) -> str:
    s = name.strip().lower().replace(" ", "_").replace("-", "_")
    return s


# Synscapes-style labels (extend as needed when parsing actual JSON/TXT)
SYNSCAPES_TO_UNIFIED: dict[str, UnifiedClass] = {
    "car": UnifiedClass.CAR,
    "vehicle": UnifiedClass.CAR,
    "pedestrian": UnifiedClass.PEDESTRIAN,
    "person": UnifiedClass.PEDESTRIAN,
    "truck": UnifiedClass.TRUCK,
    "bus": UnifiedClass.TRUCK,
}

# RealDriveSim / Cosmos-style (see reannotate_labels.TYPE_MAP patterns)
REALDRIVESIM_TO_UNIFIED: dict[str, UnifiedClass] = {
    "automobile": UnifiedClass.CAR,
    "car": UnifiedClass.CAR,
    "person": UnifiedClass.PEDESTRIAN,
    "pedestrian": UnifiedClass.PEDESTRIAN,
    "stroller": UnifiedClass.PEDESTRIAN,
    "motorcycle": UnifiedClass.PEDESTRIAN,  # small object; map to Ped for 3-class study
    "bicycle": UnifiedClass.PEDESTRIAN,
    "rider": UnifiedClass.PEDESTRIAN,
    "cyclist": UnifiedClass.PEDESTRIAN,
    "heavy_truck": UnifiedClass.TRUCK,
    "medium_truck": UnifiedClass.TRUCK,
    "mediumtruck": UnifiedClass.TRUCK,
    "bus": UnifiedClass.TRUCK,
    "school_bus": UnifiedClass.TRUCK,
}

# UrbanSyn / HuggingFace JSON (see urbansyn_summary.json: car, person, motorcycle, …)
URBANSYN_TO_UNIFIED: dict[str, UnifiedClass] = {
    "car": UnifiedClass.CAR,
    "pedestrian": UnifiedClass.PEDESTRIAN,
    "person": UnifiedClass.PEDESTRIAN,
    "truck": UnifiedClass.TRUCK,
    "bus": UnifiedClass.TRUCK,
    # Vulnerable road users → Pedestrian (3-class collapse)
    "motorcycle": UnifiedClass.PEDESTRIAN,
    "rider": UnifiedClass.PEDESTRIAN,
    "bicycle": UnifiedClass.PEDESTRIAN,
    # Large rigid vehicle → Truck anchor (rare class in UrbanSyn)
    "train": UnifiedClass.TRUCK,
}

REGISTRY: dict[str, Mapping[str, UnifiedClass]] = {
    "synscapes": SYNSCAPES_TO_UNIFIED,
    "realdrivesim": REALDRIVESIM_TO_UNIFIED,
    "urbansyn": URBANSYN_TO_UNIFIED,
}


@dataclass(frozen=True)
class MappedLabel:
    unified_id: int
    unified_name: str
    source: str


def map_label(
    dataset_key: str,
    raw_label: str,
    *,
    drop_misc: bool = True,
) -> Optional[MappedLabel]:
    """
    Map a raw class string to unified 3-class.

    dataset_key: 'synscapes' | 'realdrivesim' | 'urbansyn' (lowercase)
    """
    table = REGISTRY.get(dataset_key.lower())
    if table is None:
        raise ValueError(f"Unknown dataset_key: {dataset_key}")

    key = normalize_class_name(raw_label)
    u = table.get(key)
    if u is None:
        # try direct substring match for compound names
        for k, v in table.items():
            if k in key or key in k:
                u = v
                break
    if u is None:
        return None if drop_misc else None

    name = CANONICAL_NAMES[int(u)]
    return MappedLabel(unified_id=int(u), unified_name=name, source=raw_label)


def map_dataset_name(dataset: str) -> str:
    d = dataset.lower().strip()
    if "synscape" in d:
        return "synscapes"
    if "urban" in d:
        return "urbansyn"
    if "real" in d or "cosmos" in d or "drive" in d:
        return "realdrivesim"
    return d
