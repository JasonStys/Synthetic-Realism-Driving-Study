"""
Structured logging + alert rules for BTL (FC reinit, class delta, edge Chamfer, fusion).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MapMetrics:
    """BTL detection metrics — report mAP50, mAP50-95, per-class AP, and F1 (not top-1 accuracy)."""

    mAP50: float = 0.0
    mAP50_95: float = 0.0
    mAP: float = 0.0  # legacy: set to mAP50_95 for Ultralytics-compatible summaries
    mAP_car: float = 0.0
    mAP_ped: float = 0.0
    macro_F1: float = 0.0
    F1_car: float = 0.0
    F1_ped: float = 0.0
    F1_truck: float = 0.0
    delta_car_minus_ped: float = 0.0

    def __post_init__(self) -> None:
        self.delta_car_minus_ped = float(self.mAP_car - self.mAP_ped)


@dataclass
class EdgeIntegrity:
    chamfer_car: float = 0.0
    chamfer_ped: float = 0.0
    chamfer_mean: float = 0.0


@dataclass
class BridgeMetrics:
    fc_reinit_done: bool = False
    feat_l2_synth_minus_real: float = 0.0


@dataclass
class EpochLog:
    epoch: int
    phase: str  # synth_pretrain | bridge | real_finetune
    synth_val: MapMetrics = field(default_factory=MapMetrics)
    real_probe: MapMetrics = field(default_factory=MapMetrics)
    edge: EdgeIntegrity = field(default_factory=EdgeIntegrity)
    bridge: BridgeMetrics = field(default_factory=BridgeMetrics)
    fusion: Optional[Dict[str, float]] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = utc_now_iso()
        return d


def check_fc_reinit_alerts(
    pre_real: MapMetrics,
    post_real: MapMetrics,
    pre_synth: MapMetrics,
    post_synth: MapMetrics,
    pre_feat_dist: float,
    post_feat_dist: float,
    *,
    epsilon_map: float = 0.005,
) -> List[str]:
    """
    Return alert strings if FC reinit fails to reduce synthetic-to-real artifact bias.

    Failure modes:
    - bridge_ineffective: real mAP does not improve vs pre-bridge while synth stays high
    - head_stuck_synthetic: large synth mAP, flat real mAP
    - feature_gap_unchanged: feature distance synth-real does not shrink
    - class_gap_worsens: Car-Ped delta grows on real
    """
    alerts: List[str] = []

    if post_real.mAP <= pre_real.mAP + epsilon_map and post_synth.mAP >= pre_synth.mAP - epsilon_map:
        alerts.append("bridge_ineffective: real probe not improving while synth remains strong")

    if post_synth.mAP > 0.5 and post_real.mAP < pre_real.mAP + epsilon_map:
        alerts.append("head_stuck_synthetic: high synthetic mAP without real gain")

    if post_feat_dist >= pre_feat_dist - epsilon_map:
        alerts.append("feature_gap_unchanged: feat_l2_synth_minus_real did not decrease after reinit")

    d_pre = pre_real.delta_car_minus_ped
    d_post = post_real.delta_car_minus_ped
    if d_post > d_pre + epsilon_map:
        alerts.append("class_gap_worsens: Car-Ped mAP gap widened on real after bridge")

    return alerts


def fusion_gain_dict(mAP_rgb: float, mAP_fusion: float) -> Dict[str, float]:
    gain = float(mAP_fusion - mAP_rgb)
    rel = float(gain / max(mAP_rgb, 1e-6))
    return {
        "mAP_adverse_rgb_only": mAP_rgb,
        "mAP_adverse_fusion": mAP_fusion,
        "gain_fusion_absolute": gain,
        "gain_fusion_relative": rel,
    }


def synth_saturation_epoch(
    history_synth_mAP: List[float],
    *,
    min_delta: float = 0.0005,
    patience: int = 3,
) -> Optional[int]:
    """First epoch index (0-based) where |Δ mAP| < min_delta for `patience` consecutive steps."""
    h = history_synth_mAP
    if len(h) < patience + 1:
        return None
    for i in range(patience, len(h)):
        window = h[i - patience : i + 1]
        if all(abs(window[j] - window[j - 1]) < min_delta for j in range(1, len(window))):
            return i - patience + 1
    return None
