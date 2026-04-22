# -*- coding: utf-8 -*-
"""
diagnose_alignment.py — Single-image diagnostic for BTL Phase 1.
Verifies predicted vs ground-truth box coordinates and class IDs on KITTI.
"""

import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
from model_factory import build_model
import json
import numpy as np

# Mirroring synth_train.py normalization and mapping
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

KITTI_TO_BTL = {
    "Car":            1,
    "Van":            1,
    "Pedestrian":     2,
    "Person_sitting": 2,
    "Truck":          3,
}

def load_kitti_gt(lbl_path: Path, target_size: tuple[int, int], orig_size: tuple[int, int]):
    target_h, target_w = target_size
    w_orig, h_orig = orig_size
    
    # Letterbox Resize: maintain aspect ratio by padding
    ratio = min(target_w / w_orig, target_h / h_orig)
    new_w, new_h = int(w_orig * ratio), int(h_orig * ratio)
    
    # CENTER alignment
    dx = (target_w - new_w) // 2
    dy = (target_h - new_h) // 2
    sx = sy = ratio
    
    boxes, labels = [], []
    if not lbl_path.exists():
        return boxes, labels, (ratio, dx, dy)
        
    for line in lbl_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 15: continue
        cls_str = parts[0]
        btl_id = KITTI_TO_BTL.get(cls_str)
        if btl_id is None: continue
        
        # Scale and apply offsets
        x1, y1 = float(parts[4]) * sx + dx, float(parts[5]) * sy + dy
        x2, y2 = float(parts[6]) * sx + dx, float(parts[7]) * sy + dy
        boxes.append([x1, y1, x2, y2])
        labels.append(btl_id)
        
    return boxes, labels, (ratio, dx, dy)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, choices=["faster_rcnn", "dino"])
    parser.add_argument("--ckpt", type=str, required=True, help="Path to weights (.pt or .pth)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to Datasets root")
    parser.add_argument("--img_idx", type=str, default="000000", help="KITTI image index (e.g. 000008)")
    parser.add_argument("--target_h", type=int, default=768)
    parser.add_argument("--target_w", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Build Model
    print(f"Building {args.arch}...")
    model = build_model(args.arch, pretrained=False).to(device)
    
    # 2. Load Weights
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"CRITICAL: Checkpoint {args.ckpt} not found!")
        return

    print(f"Loading weights from {args.ckpt}...")
    state_dict = torch.load(args.ckpt, map_location=device, weights_only=True)
    # Handle DDP prefix or different save formats
    if "model" in state_dict:
        state_dict = state_dict["model"]
    stripped_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    
    missing, unexpected = model.load_state_dict(stripped_dict, strict=False)
    if missing: print(f"Missing keys: {len(missing)}")
    if unexpected: print(f"Unexpected keys: {len(unexpected)}")

    model.eval()

    # 3. Load Image
    img_dir = Path(args.data_dir) / "real" / "kitti" / "training" / "image_2"
    lbl_dir = Path(args.data_dir) / "real" / "kitti" / "training" / "label_2"
    img_path = img_dir / f"{args.img_idx}.png"
    lbl_path = lbl_dir / f"{args.img_idx}.txt"

    if not img_path.exists():
        print(f"Image not found at {img_path}")
        return

    img_pil = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img_pil.size
    print(f"Original Image Size: {orig_w}x{orig_h}")
    print(f"Target Resize Size: {args.target_w}x{args.target_h} (Aspect Ratio Change: {orig_w/orig_h:.2f} -> {args.target_w/args.target_h:.2f})")

    # Letterbox Resize: maintain aspect ratio by padding (CENTER)
    target_h, target_w = args.target_h, args.target_w
    ratio = min(target_w / orig_w, target_h / orig_h)
    new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
    
    img_resized = img_pil.resize((new_w, new_h), Image.BILINEAR)
    img_final = Image.new("RGB", (target_w, target_h), (128, 128, 128))
    
    dx_img = (target_w - new_w) // 2
    dy_img = (target_h - new_h) // 2
    img_final.paste(img_resized, (dx_img, dy_img))

    img_np = np.array(img_final, dtype=np.float32) / 255.0
    img_t = TF.normalize(torch.from_numpy(img_np).permute(2, 0, 1), IMG_MEAN, IMG_STD).unsqueeze(0).to(device)

    # 4. Inference (Raw)
    print("\n--- INFERENCE RESULTS (No Threshold) ---")
    with torch.no_grad():
        if args.arch == "dino":
            # Accessing the internal local detr to avoid the 0.05 threshold in _DETRLossWrapper
            outputs = model.model(img_t)
            logits = outputs["pred_logits"][0] # [NQ, NUM_CLASSES+1]
            boxes  = outputs["pred_boxes"][0]  # [NQ, 4] (normalized cxcywh)
            
            probs = F.softmax(logits, dim=-1)
            scores, labels = probs[:, :-1].max(-1)
            
            # Print top 15 by score
            top_indices = torch.argsort(scores, descending=True)[:15]
            for idx in top_indices:
                s = scores[idx].item()
                l = labels[idx].item() + 1 # BTL 1-indexed
                b = boxes[idx]
                # Convert to absolute xyxy
                cx, cy, bw, bh = b.tolist()
                x1 = (cx - bw/2) * args.target_w
                y1 = (cy - bh/2) * args.target_h
                x2 = (cx + bw/2) * args.target_w
                y2 = (cy + bh/2) * args.target_h
                print(f"Conf: {s:.4f} | Label: {l} | Box(xyxy): [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        
        else: # Faster R-CNN
            # Faster R-CNN usually doesn't expose raw proposals easily without thresholding in torchvision
            # but we can look at the results. torchvision default score_thresh is 0.05.
            # We would need to monkeypatch or reach into roi_heads.
            outputs = model(img_t)
            res = outputs[0]
            boxes = res["boxes"]
            labels = res["labels"]
            scores = res["scores"]
            
            for i in range(min(len(boxes), 15)):
                print(f"Conf: {scores[i]:.4f} | Label: {labels[i]} | Box(xyxy): {boxes[i].tolist()}")

    # 5. Ground Truth
    print("\n--- GROUND TRUTH ---")
    gt_boxes, gt_labels, (ratio, dx, dy) = load_kitti_gt(lbl_path, (args.target_h, args.target_w), (orig_w, orig_h))
    print(f"Alignment Info: scale={ratio:.4f}, dx={dx}, dy={dy}")
    for b, l in zip(gt_boxes, gt_labels):
        print(f"Label: {l} | Box(xyxy): {b}")

    print("\nDiagnostic Complete.")

if __name__ == "__main__":
    main()
