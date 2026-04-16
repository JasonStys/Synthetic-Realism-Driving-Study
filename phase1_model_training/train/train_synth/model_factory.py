# -*- coding: utf-8 -*-
"""
model_factory.py — Model factory for BTL Phase 1 (train_synth pipeline).

Supported architectures:
  faster_rcnn — torchvision FasterRCNN v2 with frozen ResNet-50 FPN backbone
  dino        — Self-contained DETR-style transformer detector.
                Uses torchvision ResNet-50 backbone (same weights already
                cached by faster_rcnn jobs) + PyTorch built-in nn.Transformer.
                Zero internet access required at runtime.

NOTE: scipy is imported lazily inside _hungarian_matching so that faster_rcnn
jobs do not fail if scipy is not installed.
"""

from __future__ import annotations
from pathlib import Path
import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

NUM_CLASSES = 3   # car, pedestrian, truck


def _freeze_bn(model: nn.Module) -> None:
    """
    Freeze all BatchNorm layers (set to eval mode, stop tracking running stats).
    Called after unfreezing the backbone so that BN running stats stay locked
    to ImageNet values. Without this, BN stats computed on batch=8 synthetic
    images diverge from the real KITTI distribution, hurting val mAP.
    """
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            m.weight.requires_grad = False
            m.bias.requires_grad   = False


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    arch = arch.lower().strip()
    if arch in ("faster_rcnn", "fasterrcnn"):
        return _build_faster_rcnn(pretrained)
    elif arch == "dino":
        return _build_dino(pretrained)
    else:
        raise ValueError(f"Unknown architecture: '{arch}'. Supported: faster_rcnn, dino")


# ---------------------------------------------------------------------------
# Faster R-CNN (Phase 1.5 Architecture)
# ---------------------------------------------------------------------------

def _build_faster_rcnn(pretrained: bool = True) -> nn.Module:
    """
    Faster R-CNN v2 with full fine-tuning (freeze_backbone: false per protocol.yaml).
    The backbone adapts to the synthetic domain distribution alongside the ROI head.
    ImageNet pretraining is used as the weight initialization point.
    """
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    # Initialize architecture without downloading
    model = fasterrcnn_resnet50_fpn_v2(weights=None)

    if pretrained:
        # Prioritize local weights for HPC systems
        weights_path = Path(__file__).parent / "weights" / "fasterrcnn_resnet50_fpn_v2.pth"
        if weights_path.exists():
            log.info(f"Loading Faster R-CNN weights from local file: {weights_path}")
            state = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state)
        else:
            # Fallback to torchvision default (uses local hub cache if available, else attempts download)
            log.warning(f"Local weights not found at {weights_path}. Falling back to torchvision cache.")
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    # Backbone is fully trainable — freeze_backbone: false per protocol.yaml
    for param in model.backbone.parameters():
        param.requires_grad = True

    # Replace box predictor head for NUM_CLASSES + 1 (background)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)

    # All parameters trainable
    for param in model.parameters():
        param.requires_grad = True

    # Freeze BN layers: prevents batch=8 synthetic stats from drifting
    # away from ImageNet values and corrupting real KITTI validation.
    _freeze_bn(model)

    return model


# ---------------------------------------------------------------------------
# DINO — Self-contained DETR-style detector (NO torch.hub, NO internet)
# ---------------------------------------------------------------------------

class _LocalDETR(nn.Module):
    """
    Minimal DETR-style transformer detector built entirely from PyTorch/torchvision.
    Outputs {"pred_logits": (B, Q, C+1), "pred_boxes": (B, Q, 4)} matching the
    _DETRLossWrapper interface.

    Backbone: torchvision ResNet-50 layer4 (2048 ch) — weights already cached
              from Faster R-CNN jobs, no download required.
    Encoder/Decoder: torch.nn.Transformer (built-in, no download required).
    """
    NUM_QUERIES = 100
    HIDDEN_DIM  = 256
    NHEADS      = 8
    ENC_LAYERS  = 6
    DEC_LAYERS  = 6

    def __init__(self, backbone: nn.Module):
        super().__init__()
        H = self.HIDDEN_DIM

        self.backbone   = backbone          # frozen ResNet-50
        self.input_proj = nn.Conv2d(2048, H, kernel_size=1)  # channel reduction

        self.transformer = nn.Transformer(
            d_model=H,
            nhead=self.NHEADS,
            num_encoder_layers=self.ENC_LAYERS,
            num_decoder_layers=self.DEC_LAYERS,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=False,   # (S, B, E) convention — matches manual pos encoding
            norm_first=True,     # ESSENTIAL for stable FP16 / AMP training
        )

        # Detection heads
        self.class_embed = nn.Linear(H, NUM_CLASSES + 1)
        self.bbox_embed  = nn.Sequential(
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, H), nn.ReLU(),
            nn.Linear(H, 4),
        )

        # Learned spatial positional encoding (row + col embeddings)
        self.row_embed   = nn.Embedding(50, H // 2)
        self.col_embed   = nn.Embedding(50, H // 2)

        # Learned object queries
        self.query_embed = nn.Embedding(self.NUM_QUERIES, H)

        self._init_weights()

    def _init_weights(self):
        for m in [self.input_proj, self.class_embed, self.bbox_embed,
                  self.transformer]:
            for p in m.parameters() if hasattr(m, 'parameters') else []:
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through ResNet-50 up to layer4, returning (B, 2048, H/32, W/32)."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x

    def _positional_encoding(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """Returns (H*W, 1, hidden_dim) sinusoidal-like 2D position encoding."""
        i = torch.arange(W, device=device)
        j = torch.arange(H, device=device)
        # Clamp to embedding size
        i = i.clamp(max=self.col_embed.num_embeddings - 1)
        j = j.clamp(max=self.row_embed.num_embeddings - 1)
        x_emb = self.col_embed(i)                              # (W, D/2)
        y_emb = self.row_embed(j)                              # (H, D/2)
        pos = torch.cat([
            x_emb.unsqueeze(0).expand(H, -1, -1),             # (H, W, D/2)
            y_emb.unsqueeze(1).expand(-1, W, -1),             # (H, W, D/2)
        ], dim=-1)                                             # (H, W, D)
        return pos.flatten(0, 1).unsqueeze(1)                  # (H*W, 1, D)

    def forward(self, x: torch.Tensor) -> dict:
        # 1. Backbone features
        feats = self._extract_features(x)          # (B, 2048, h, w)
        h_feat = self.input_proj(feats)             # (B, D, h, w)
        B, D, h, w = h_feat.shape

        # 2. Flatten spatial dims → (h*w, B, D)  +  positional encoding
        src = h_feat.flatten(2).permute(2, 0, 1)   # (h*w, B, D)
        pos = self._positional_encoding(h, w, x.device).expand(-1, B, -1)
        src = src + pos

        # 3. Object queries → (Q, B, D)
        tgt = self.query_embed.weight.unsqueeze(1).expand(-1, B, -1)

        # 4. Transformer encoder + decoder
        hs = self.transformer(src, tgt)             # (Q, B, D)
        hs = hs.permute(1, 0, 2)                    # (B, Q, D)

        # 5. Prediction heads
        pred_logits = self.class_embed(hs)                  # (B, Q, C+1)
        pred_boxes  = self.bbox_embed(hs).sigmoid()         # (B, Q, 4) cxcywh [0,1]

        return {"pred_logits": pred_logits, "pred_boxes": pred_boxes}


def _build_dino(pretrained: bool = True) -> nn.Module:
    """
    DETR-style transformer detector. Self-contained — no internet required.
    ResNet-50 weights are loaded from the bundled local .pth file committed
    alongside this script (weights/resnet50_imagenet.pth), so compute nodes
    never need outbound network access.
    """
    from torchvision.models import resnet50

    backbone = resnet50(weights=None)  # architecture only, no download

    if pretrained:
        # Load from local file — path relative to this script's directory
        weights_path = Path(__file__).parent / "weights" / "resnet50_imagenet.pth"
        if not weights_path.exists():
            raise FileNotFoundError(
                f"ResNet-50 weights not found at {weights_path}.\n"
                "Run locally:  python -c \"from torchvision.models import resnet50, "
                "ResNet50_Weights; import torch; torch.save("
                "resnet50(weights=ResNet50_Weights.DEFAULT).state_dict(), "
                "'phase1_model_training/train/train_synth/weights/resnet50_imagenet.pth')\""
            )
        state = torch.load(weights_path, map_location="cpu")
        backbone.load_state_dict(state)

    # Backbone is fully trainable — freeze_backbone: false per protocol.yaml
    for param in backbone.parameters():
        param.requires_grad = True

    detr = _LocalDETR(backbone)

    # All parameters trainable
    for param in detr.parameters():
        param.requires_grad = True

    # Freeze BN layers in backbone: same reason as Faster R-CNN above.
    _freeze_bn(detr)

    return _DETRLossWrapper(detr)


# ---------------------------------------------------------------------------
# DETR Loss Wrapper — training / inference API
# ---------------------------------------------------------------------------

class _DETRLossWrapper(nn.Module):
    """
    Wraps _LocalDETR to provide model(images, targets) -> loss_dict interface.
    Handles coordinate normalization and Hungarian matching.
    scipy imported lazily — only required when training DINO (not faster_rcnn).
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.num_classes = NUM_CLASSES

        # Standard DETR loss weights
        self.weight_dict = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        outputs = self.model(images)
        h, w = images.shape[-2:]

        # ------------------------------------------------------------------
        # Inference / evaluation mode
        # ------------------------------------------------------------------
        if not self.training or targets is None:
            logits = outputs["pred_logits"]
            boxes  = outputs["pred_boxes"]

            probs  = F.softmax(logits, dim=-1)
            scores, labels = probs[..., :-1].max(-1)
            labels = labels + 1   # 0-base → 1-base BTL protocol

            # Denormalize cxcywh [0,1] → xyxy pixels
            res = boxes.clone()
            res[..., 0] = (boxes[..., 0] - boxes[..., 2] / 2) * w
            res[..., 1] = (boxes[..., 1] - boxes[..., 3] / 2) * h
            res[..., 2] = (boxes[..., 0] + boxes[..., 2] / 2) * w
            res[..., 3] = (boxes[..., 1] + boxes[..., 3] / 2) * h

            return [
                {"boxes": res[i], "scores": scores[i], "labels": labels[i]}
                for i in range(len(images))
            ]

        # ------------------------------------------------------------------
        # Training mode
        # ------------------------------------------------------------------
        indices    = self._hungarian_matching(outputs, targets, (h, w))
        loss_ce    = self._loss_labels(outputs, targets, indices)
        loss_bbox, loss_giou = self._loss_boxes(outputs, targets, indices, (h, w))
        
        losses = {
            "loss_ce":   loss_ce   * self.weight_dict["loss_ce"],
            "loss_bbox": loss_bbox * self.weight_dict["loss_bbox"],
            "loss_giou": loss_giou * self.weight_dict["loss_giou"],
        }
        return losses

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _hungarian_matching(self, outputs: dict, targets: list[dict], size: tuple[int, int]):
        """Lazy scipy import — only reached during DINO training."""
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            raise ImportError(
                "scipy is required for DINO training (Hungarian matching). "
                "Install with: pip install scipy  (inside the conda env)"
            )

        out_prob = F.softmax(outputs["pred_logits"], dim=-1)
        out_bbox = outputs["pred_boxes"]
        bs       = out_prob.shape[0]

        indices = []
        for i in range(bs):
            tgt_ids  = targets[i]["labels"] - 1           # 1-base → 0-base
            tgt_bbox = self._normalize_boxes(targets[i]["boxes"], size)

            if len(tgt_ids) == 0:
                indices.append((
                    torch.empty(0, dtype=torch.long),
                    torch.empty(0, dtype=torch.long),
                ))
                continue

            cost_class = -out_prob[i][:, tgt_ids]
            cost_bbox  = torch.cdist(out_bbox[i], tgt_bbox, p=1)
            
            # Add GIOU to matching cost for better assignments
            cost_giou  = -self._calculate_giou(
                self._box_cxcywh_to_xyxy(out_bbox[i]),
                self._box_cxcywh_to_xyxy(tgt_bbox)
            )
            
            C = (1.0 * cost_class + 5.0 * cost_bbox + 2.0 * cost_giou).detach().cpu().numpy()
            src_idx, tgt_idx = linear_sum_assignment(C)
            indices.append((
                torch.as_tensor(src_idx, dtype=torch.long),
                torch.as_tensor(tgt_idx, dtype=torch.long),
            ))

        return indices

    def _normalize_boxes(self, boxes: torch.Tensor, size: tuple[int, int]):
        """xyxy pixels → cxcywh [0, 1]"""
        h, w = size
        cx = (boxes[:, 0] + boxes[:, 2]) / (2 * max(w, 1))
        cy = (boxes[:, 1] + boxes[:, 3]) / (2 * max(h, 1))
        bw = (boxes[:, 2] - boxes[:, 0]) / max(w, 1)
        bh = (boxes[:, 3] - boxes[:, 1]) / max(h, 1)
        return torch.stack([cx, cy, bw, bh], dim=1)

    def _box_cxcywh_to_xyxy(self, x: torch.Tensor) -> torch.Tensor:
        cx, cy, w, h = x.unbind(-1)
        b = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
        return torch.stack(b, dim=-1)

    def _calculate_iou(self, b1: torch.Tensor, b2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (iou, union) for two sets of boxes (N, 4) and (M, 4)"""
        area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
        area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])

        lt = torch.max(b1[:, None, :2], b2[:, :2])  # [N, M, 2]
        rb = torch.min(b1[:, None, 2:], b2[:, 2:])  # [N, M, 2]

        wh = (rb - lt).clamp(min=0)  # [N, M, 2]
        inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

        union = area1[:, None] + area2 - inter
        return inter / union, union

    def _calculate_giou(self, b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
        """Generalized IoU (N, M)"""
        iou, union = self._calculate_iou(b1, b2)

        lt = torch.min(b1[:, None, :2], b2[:, :2])
        rb = torch.max(b1[:, None, 2:], b2[:, 2:])

        wh = (rb - lt).clamp(min=0)
        area_c = wh[:, :, 0] * wh[:, :, 1]

        return iou - (area_c - union) / area_c.clamp(min=1e-6)

    def _loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]
        bs, nq     = src_logits.shape[:2]
        target_cls = torch.full(
            (bs, nq), self.num_classes, dtype=torch.long, device=src_logits.device
        )
        for i, (src_idx, tgt_idx) in enumerate(indices):
            if len(tgt_idx) > 0:
                target_cls[i, src_idx] = (
                    targets[i]["labels"][tgt_idx] - 1
                ).to(src_logits.device)
        return F.cross_entropy(src_logits.transpose(1, 2), target_cls)

    def _loss_boxes(self, outputs, targets, indices, size):
        src_boxes = outputs["pred_boxes"]
        loss_l1, loss_giou = [], []
        for i, (src_idx, tgt_idx) in enumerate(indices):
            if len(tgt_idx) > 0:
                src_b = src_boxes[i, src_idx]
                tgt_b = self._normalize_boxes(targets[i]["boxes"][tgt_idx], size).to(src_b.device)
                
                loss_l1.append(F.l1_loss(src_b, tgt_b, reduction="none").sum(-1).mean())
                
                giou = self._calculate_giou(
                    self._box_cxcywh_to_xyxy(src_b),
                    self._box_cxcywh_to_xyxy(tgt_b)
                )
                loss_giou.append(1 - torch.diag(giou).mean())
        
        if not loss_l1:
            z = torch.tensor(0.0, device=src_boxes.device, requires_grad=True)
            return z, z
            
        return torch.stack(loss_l1).mean(), torch.stack(loss_giou).mean()
