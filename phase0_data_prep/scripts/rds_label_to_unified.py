"""
Map RealDriveSim 2D label rows → BTL unified class using ``attributes.vehicle_type``.

Skips static infrastructure (traffic lights, signs, poles, meshes) that have no driving agent.
"""
from __future__ import annotations

import re
from typing import Optional

from pathlib import Path
import sys

_PM = Path(__file__).resolve().parents[2] / "phase1_model_training"
if str(_PM) not in sys.path:
    sys.path.insert(0, str(_PM))

from src.class_mapping import map_label  # noqa: E402


def _norm_vt(vt: str) -> str:
    return (vt or "").strip().lower()


def vehicle_type_to_unified(vehicle_type: str) -> Optional[tuple[int, str]]:
    """
    Return (unified_id, canonical_name) or None to skip (background / static).
    """
    s = _norm_vt(vehicle_type)
    if not s or s.startswith("blueprint"):
        return None

    # Pedestrians / VRU (Cosmos uses char_* for pedestrians)
    if s.startswith("char_") or "pedestrian" in s or "person" in s:
        m = map_label("realdrivesim", "pedestrian", drop_misc=True)
        return (m.unified_id, m.unified_name) if m else None
    if "motorcycle" in s or "bicycle" in s or "moped" in s or "stroller" in s:
        m = map_label("realdrivesim", "motorcycle", drop_misc=True)
        return (m.unified_id, m.unified_name) if m else None

    # Trucks / buses
    if "truck" in s or "bus" in s or "semi" in s or "school" in s:
        m = map_label("realdrivesim", "heavy_truck", drop_misc=True)
        return (m.unified_id, m.unified_name) if m else None

    # Cars (vehicle_type uses sedan, compact, pickup, sport, mini, ultra, suv patterns)
    car_tokens = (
        "sedan",
        "compact",
        "pickup",
        "sport",
        "mini",
        "ultra",
        "midsize",
        "coupe",
        "suv",
        "hatch",
        "wagon",
        "van",
        "automobile",
    )
    if any(t in s for t in car_tokens):
        m = map_label("realdrivesim", "car", drop_misc=True)
        return (m.unified_id, m.unified_name) if m else None

    # Static / infrastructure — skip
    skip_tokens = (
        "traffic",
        "sign",
        "streetlight",
        "street_light",
        "lamp",
        "post",
        "mesh",
        "arm",
        "trash",
        "barrier",
        "cone",
        "building",
        "sky",
        "parking",
    )
    if any(t in s for t in skip_tokens):
        return None
    if s.startswith("sm_") or s.startswith("sm"):
        return None

    # Rare / unknown — try class_id fallback via map_label on last token
    if re.search(r"(car|auto|vehicle)", s):
        m = map_label("realdrivesim", "car", drop_misc=True)
        return (m.unified_id, m.unified_name) if m else None

    return None


def raw_annotation_to_unified(ann: dict) -> Optional[tuple[int, str]]:
    """One 2D annotation dict → unified or None."""
    attrs = ann.get("attributes") or {}
    vt = attrs.get("vehicle_type")
    if isinstance(vt, str) and vt.strip():
        u = vehicle_type_to_unified(vt)
        if u is not None:
            return u
    # Fallback: numeric class_id sometimes aligns with Cosmos coarse types (not reliable)
    return None
