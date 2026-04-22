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
# DINO multi-crop
# ---------------------------------------------------------------------------

class DINOMultiCrop:
    """
    Generates 1 global crop + n_local local crops per image for DINO training.
    Returns list of tensors: [global_crop, local_1, ..., local_n].
    """
    def __init__(
        self,
        global_scale: tuple[float, float] = (0.4, 1.0),
        local_scale:  tuple[float, float] = (0.05, 0.4),
        n_local: int = 8,
        img_size: int = 224,
        local_size: int = 96,
        mean: list[float] = (0.485, 0.456, 0.406),
        std:  list[float] = (0.229, 0.224, 0.225),
    ):
        self.n_local = n_local
        self.global_transform = T.Compose([
            T.RandomResizedCrop(img_size,  scale=global_scale, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=23),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        self.local_transform = T.Compose([
            T.RandomResizedCrop(local_size, scale=local_scale, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.4, 0.4, 0.2, 0.1),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=11),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])

    def __call__(self, pil_img) -> list[torch.Tensor]:
        crops = [self.global_transform(pil_img)]
        crops += [self.local_transform(pil_img) for _ in range(self.n_local)]
        return crops


# ---------------------------------------------------------------------------
# Standard detection augments (YOLO / Faster R-CNN)
# ---------------------------------------------------------------------------

class DetectionAugment:
    """
    Season 2: Scale Jitter + Color Augmentation.
    Randomly scales synthetic images down (0.5-1.0) and pads back to target
    resolution to match KITTI size statistics without reducing native pixel density.
    """
    def __init__(self, p_flip: float = 0.5, scale_range: tuple[float, float] = (0.5, 1.0)):
        self.p_flip = p_flip
        self.scale_range = scale_range
        self.color = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05)
        self.blur = T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0))
        self.erase = T.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0.5)

    def __call__(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, H, W = image.shape

        # 1. Color jitter
        image = self.color(image)

        # 2. Scale Jitter (Random Zoom Out)
        s = random.uniform(*self.scale_range)
        if s < 1.0:
            new_h, new_w = int(H * s), int(W * s)
            # Resize
            image = F.interpolate(image.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0)
            # Center Pad back to original resolution
            pad_h, pad_w = H - new_h, W - new_w
            dx, dy = pad_w // 2, pad_h // 2
            image = F.pad(image, (dx, pad_w - dx, dy, pad_h - dy), value=0.5) # Gray pad
            
            # Update boxes
            if boxes.numel() > 0:
                boxes = boxes * s
                boxes[:, [0, 2]] += dx
                boxes[:, [1, 3]] += dy

        # 3. Random horizontal flip
        if random.random() < self.p_flip:
            image = TF.hflip(image)
            if boxes.numel() > 0:
                x1 = W - boxes[:, 2]
                x2 = W - boxes[:, 0]
                boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], dim=1)

        # 4. Gaussian Blur (p=0.3) - Kernel 5x5, Sigma 0.1-2.0
        if random.random() < 0.3:
            image = self.blur(image)

        # 5. Random Erasing (p=0.5) - Scale 0.02-0.2
        # Applied last to ensure patches cover final synthesized features
        image = self.erase(image)

        return image, boxes
