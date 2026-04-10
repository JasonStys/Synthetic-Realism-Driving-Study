# -*- coding: utf-8 -*-
"""
models.py — Model factory for BTL Phase 1 (Synthetic-Only Eval Pipeline).

Supported architectures:
  faster_rcnn — torchvision FasterRCNN with ResNet-50 FPN backbone
  dino        — Facebook DINO ViT-S/16 with detection head (Faster R-CNN wrapper)

No backbone layers are frozen — entire network learns from synthetic distribution
per BTL++ protocol.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

NUM_CLASSES = 3   # car, pedestrian, truck


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    arch = arch.lower().strip()
    if arch in ("faster_rcnn", "fasterrcnn"):
        return _build_faster_rcnn(pretrained)
    elif arch == "dino":
        return _build_dino(pretrained)
    else:
        raise ValueError(f"Unknown or unsupported architecture: {arch}. This strictly synthetic pipeline only supports faster_rcnn and dino.")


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
    DINO ViT-S/16 backbone wrapped in a Faster R-CNN detector using spatial patch pooling.
    Uses torch.hub to load Facebook's DINO weights.
    """
    backbone = torch.hub.load(
        "facebookresearch/dino:main",
        "dino_vits16",
        pretrained=pretrained,
    )
    
    class DINOBackbone(nn.Module):
        def __init__(self, dino):
            super().__init__()
            self.dino = dino
            # DINO ViT-small has embed_dim=384
            self.out_channels = 384
            
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            B, _, H, W = x.shape
            
            # Extract features from last block (n=1)
            feats = self.dino.get_intermediate_layers(x, n=1)[0]
            
            # feats shape: [B, N, C]
            # N = num patches + 1 (for cls token)
            # Drop CLS token
            patch_tokens = feats[:, 1:]
            
            h, w = H // 16, W // 16
            
            # [B, C, h, w]
            feat_map = patch_tokens.transpose(1, 2).reshape(B, 384, h, w)
            return {"0": feat_map}
            
    wrapped_backbone = DINOBackbone(backbone)
    # The FasterRCNN backbone requires the out_channels attribute
    wrapped_backbone.out_channels = 384
    
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.ops import MultiScaleRoIAlign
    
    # Custom anchor generator for a single feature map (since DINO only outputs {"0": feat_map})
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )
    
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    model = FasterRCNN(
        wrapped_backbone,
        num_classes=NUM_CLASSES + 1,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )

    for p in model.parameters():
        p.requires_grad = True

    return model
