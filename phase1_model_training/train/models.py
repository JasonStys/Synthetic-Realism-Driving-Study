# -*- coding: utf-8 -*-
"""
models.py — Model factory for BTL Phase 1.

Supported architectures:
  yolov8      — Ultralytics YOLOv8m (detection head, 3 classes)
  yolov10     — Ultralytics YOLOv10m
  faster_rcnn — torchvision FasterRCNN with ResNet-50 FPN backbone
  dino        — Facebook DINO ViT-S/16 with detection head

No backbone layers are frozen — entire network learns from synthetic distribution
per BTL++ protocol (Stage 1 / Synthetic Foundation).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

NUM_CLASSES = 3   # car, pedestrian, truck


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "yolov8":
        return _build_yolov8(pretrained)
    elif arch == "yolov10":
        return _build_yolov10(pretrained)
    elif arch in ("faster_rcnn", "fasterrcnn"):
        return _build_faster_rcnn(pretrained)
    elif arch == "dino":
        return _build_dino(pretrained)
    else:
        raise ValueError(f"Unknown architecture: {arch}")


# ---------------------------------------------------------------------------
# YOLOv8
# ---------------------------------------------------------------------------

# Under phase1_model_training/outputs/... (not repo-root outputs/)
_PRETRAINED_DIR = Path(__file__).resolve().parents[1] / "outputs" / "weights" / "pretrained"


def _ultralytics_weight_file(filename: str, env_override: str | None) -> str:
    """Prefer repo pretrained dir, then optional env path, else Ultralytics hub name."""
    local = _PRETRAINED_DIR / filename
    if local.is_file():
        return str(local)
    if env_override:
        alt = os.environ.get(env_override, "").strip()
        if alt and Path(alt).is_file():
            return alt
    return filename


def _build_yolov8(pretrained: bool) -> nn.Module:
    from ultralytics import YOLO
    if pretrained:
        weights = _ultralytics_weight_file("yolov8m.pt", "BTL_YOLOV8_PT")
    else:
        weights = "yolov8m.yaml"
    model = YOLO(weights)
    # Ultralytics wraps nn.Module; return the inner model for DDP wrapping
    # We subclass to expose standard forward(images) -> loss dict interface
    return _UltralyticsWrapper(model, nc=NUM_CLASSES)


def _build_yolov10(pretrained: bool) -> nn.Module:
    from ultralytics import YOLO
    if pretrained:
        weights = _ultralytics_weight_file("yolov10m.pt", "BTL_YOLOV10_PT")
    else:
        weights = "yolov10m.yaml"
    model = YOLO(weights)
    return _UltralyticsWrapper(model, nc=NUM_CLASSES)


class _UltralyticsWrapper(nn.Module):
    """Thin wrapper so Ultralytics YOLO plays nicely with DDP + our training loop.

    Stores yolo.model (the inner nn.Module) as self.model so that PyTorch's
    .train(mode) / .parameters() walks work correctly.  The outer YOLO object
    (which overrides .train() as a training launcher) is kept as a plain
    Python reference (_yolo_ref) so it is NOT registered as a submodule.
    """
    def __init__(self, yolo_model, nc: int):
        super().__init__()
        self.model    = yolo_model.model    # inner nn.Module — registered correctly
        self.model.nc = nc                  # override num classes on Detect head
        # Store outer YOLO ref outside nn.Module's parameter tracking so that
        # PyTorch's .train(mode) walk never reaches it (YOLO.train() is not
        # the standard nn.Module method — it launches a training job).
        object.__setattr__(self, "_yolo_ref", yolo_model)

        # Ultralytics v8DetectionLoss reads model.args as an attr-accessible
        # object (hyp.box, hyp.cls, hyp.dfl).  When instantiated outside the
        # Ultralytics training pipeline, model.args is a bare 5-key dict that
        # lacks the loss hyperparameters.  Merge in YOLOv8 defaults and wrap.
        _YOLO_LOSS_DEFAULTS = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
        base = self.model.args if isinstance(self.model.args, dict) else {}
        merged = {**_YOLO_LOSS_DEFAULTS, **base}   # base overrides defaults
        from types import SimpleNamespace
        self.model.args = SimpleNamespace(**merged)

        # Ultralytics loads YOLO weights with requires_grad=False outside its
        # own training pipeline.  Enable gradients for all parameters so that
        # our custom training loop can compute and backprop the loss.
        for p in self.model.parameters():
            p.requires_grad_(True)

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        return self.model(images)

    def save_weights(self, path: Path):
        torch.save(self.model.state_dict(), path)


# ---------------------------------------------------------------------------
# Faster R-CNN
# ---------------------------------------------------------------------------

def _build_faster_rcnn(pretrained: bool) -> nn.Module:
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    # Replace box predictor head for NUM_CLASSES + background
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)

    # No backbone freezing — full network trains on synthetic data
    for p in model.parameters():
        p.requires_grad = True

    return model


# ---------------------------------------------------------------------------
# DINO
# ---------------------------------------------------------------------------

def _build_dino(pretrained: bool) -> nn.Module:
    """
    DINO ViT-S/16 backbone with a lightweight detection head.
    Uses torch.hub to load Facebook's DINO weights.
    """
    backbone = torch.hub.load(
        "facebookresearch/dino:main",
        "dino_vits16",
        pretrained=pretrained,
    )
    return _DINODetector(backbone, embed_dim=384, num_classes=NUM_CLASSES)


class _DINODetector(nn.Module):
    """
    DINO backbone + simple anchor-free detection head.
    Produces (cls_logits, bbox_deltas) from patch tokens.
    """
    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(),
            nn.Linear(256, num_classes),
        )
        self.box_head = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.ReLU(),
            nn.Linear(256, 4),
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(images)           # [B, embed_dim] CLS token
        return {
            "cls_logits":   self.cls_head(feats),
            "bbox_deltas":  self.box_head(feats),
        }
