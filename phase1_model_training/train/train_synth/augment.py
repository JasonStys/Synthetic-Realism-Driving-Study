# -*- coding: utf-8 -*-
"""
augment.py — BTL Phase 1 augmentation pipeline.

Implements:
  1. Mixup: blends two samples (alpha=0.2) — mandatory per BTL++ protocol
  2. DINO-style multi-crop: 1 global crop + 8 local crops for DINO architecture
  3. Standard geometric/color augments for YOLO/FasterRCNN
"""

from __future__ import annotations

import random
from typing import Optional

import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Mixup
# ---------------------------------------------------------------------------

def mixup_batch(
    images: torch.Tensor,
    boxes: list[torch.Tensor],
    labels: list[torch.Tensor],
    alpha: float = 0.2,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """
    Apply Mixup to a batch. Returns mixed images, original box lists,
    concatenated label lists, and lambda values per sample.

    Detection mixup: blend images, concatenate boxes+labels from both samples.
    """
    B = images.size(0)
    lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(images.device)
    lam = torch.max(lam, 1 - lam)   # ensure dominant sample has higher weight

    idx = torch.randperm(B, device=images.device)
    lam_view = lam.view(B, 1, 1, 1)
    mixed = lam_view * images + (1 - lam_view) * images[idx]

    mixed_boxes  = [torch.cat([boxes[i],  boxes[idx[i]]],  dim=0) for i in range(B)]
    mixed_labels = [torch.cat([labels[i], labels[idx[i]]], dim=0) for i in range(B)]

    return mixed, mixed_boxes, mixed_labels, lam


# ---------------------------------------------------------------------------
# Standard detection augments (YOLO / Faster R-CNN)
# ---------------------------------------------------------------------------

class DetectionAugment:
    """
    Light augmentation for detection: hflip + color jitter.
    Applies consistent transform to image and boxes.
    """
    def __init__(self, p_flip: float = 0.5):
        self.p_flip = p_flip
        self.color  = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)
        self.blur = T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0))
        self.gray = T.RandomGrayscale(p=0.2)
        self.sharpness = T.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3)
        self.autocontrast = T.RandomAutocontrast(p=0.2)

    def __call__(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, H, W = image.shape

        # Color jitter (image only)
        image = self.color(image)
        
        # Random Grayscale to force shape reliance
        image = self.gray(image)
        
        # Random Autocontrast (simulate real-world camera exposure adjustments)
        image = self.autocontrast(image)
        
        # Random Sharpness (break up perfect CGI edges)
        image = self.sharpness(image)

        # Gaussian Blur (p=0.3) to fight synthetic noise
        if random.random() < 0.3:
            image = self.blur(image)
            
        # Custom Gaussian Noise Injection (simulate camera sensor noise)
        if random.random() < 0.3:
            noise = torch.randn_like(image) * 0.05
            image = torch.clamp(image + noise, 0.0, 1.0)

        # Random horizontal flip
        if random.random() < self.p_flip:
            image = TF.hflip(image)
            if boxes.numel() > 0:
                x1 = W - boxes[:, 2]
                x2 = W - boxes[:, 0]
                boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], dim=1)

        return image, boxes
