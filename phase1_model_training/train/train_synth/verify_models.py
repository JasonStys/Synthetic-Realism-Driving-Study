# -*- coding: utf-8 -*-
"""
verify_models.py — Verification script for BTL Phase 1 models.
Checks architectures, freezing strategy, and forward pass output formats.
"""

import torch
import sys
from pathlib import Path

# Add train_synth to path if needed
sys.path.append(str(Path(__file__).parent / "train_synth"))

from model_factory import build_model

def verify_freezing(model, name):
    print(f"\n--- Verifying {name} Freezing ---")
    
    # Check if it's a wrapper (DETR)
    base_model = model.model if hasattr(model, 'model') else model
    
    backbone_frozen = True
    others_trainable = True
    
    # Heuristic check for Faster R-CNN and DETR
    if name == "faster_rcnn":
        # Backbone ResNet FPN
        for n, p in base_model.backbone.named_parameters():
            if p.requires_grad:
                print(f"  [ERROR] Backbone parameter {n} is trainable!")
                backbone_frozen = False
        # Head
        for n, p in base_model.roi_heads.named_parameters():
            if not p.requires_grad:
                print(f"  [ERROR] Roi Head parameter {n} is frozen!")
                others_trainable = False
                
    elif name == "dino/detr":
        # Backbone
        for n, p in base_model.named_parameters():
            if "backbone" in n:
                if p.requires_grad:
                    print(f"  [ERROR] Backbone parameter {n} is trainable!")
                    backbone_frozen = False
            elif any(k in n for k in ["transformer", "class_embed", "bbox_embed"]):
                if not p.requires_grad:
                    print(f"  [ERROR] {n} should be trainable but is frozen!")
                    others_trainable = False
                    
    if backbone_frozen:
        print(f"  [PASS] Backbone is fully frozen.")
    if others_trainable:
        print(f"  [PASS] Head/Transformer is trainable.")

def verify_forward_pass(model, name):
    print(f"\n--- Verifying {name} Forward Pass ---")
    model.train()
    
    # Dummy batch
    images = torch.randn(2, 3, 224, 224)
    targets = [
        {
            "boxes": torch.tensor([[10, 10, 50, 50]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.long)
        },
        {
            "boxes": torch.tensor([[20, 20, 100, 100]], dtype=torch.float32),
            "labels": torch.tensor([2], dtype=torch.long)
        }
    ]
    
    # 1. Training mode (Losses)
    try:
        losses = model(images, targets)
        if isinstance(losses, dict) and any("loss" in k.lower() for k in losses.keys()):
            print(f"  [PASS] Training mode returns loss dict: {list(losses.keys())}")
            # Check for NaN
            for k, v in losses.items():
                if torch.isnan(v):
                    print(f"  [ERROR] Loss {k} is NaN!")
        else:
            print(f"  [ERROR] Training mode did not return expected loss dict. Got: {type(losses)}")
    except Exception as e:
        print(f"  [ERROR] Training forward pass failed: {e}")
        import traceback
        traceback.print_exc()

    # 2. Eval mode (Detections)
    model.eval()
    try:
        with torch.no_grad():
            outputs = model(images)
        if isinstance(outputs, list) and len(outputs) == 2:
            keys = outputs[0].keys()
            if all(k in keys for k in ["boxes", "labels", "scores"]):
                print(f"  [PASS] Eval mode returns detection list with expected keys.")
            else:
                print(f"  [ERROR] Eval output missing keys: {keys}")
        else:
            print(f"  [ERROR] Eval output should be list of length 2. Got: {type(outputs)}")
    except Exception as e:
        print(f"  [ERROR] Eval forward pass failed: {e}")

if __name__ == "__main__":
    for arch_name in ["faster_rcnn", "dino"]:
        try:
            print(f"\n{'='*40}\nBuilding {arch_name}...")
            model = build_model(arch_name, pretrained=True)
            verify_freezing(model, "dino/detr" if arch_name == "dino" else arch_name)
            verify_forward_pass(model, arch_name)
        except Exception as e:
            print(f"Failed to build/verify {arch_name}: {e}")
            import traceback
            traceback.print_exc()
