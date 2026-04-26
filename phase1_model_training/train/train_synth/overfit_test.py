# -*- coding: utf-8 -*-
"""
overfit_test.py — Minimal Coordinate Diagnostic
Isolates the coordinate system by overfitting on 10 static images in memory.
"""

import os
import io
import json
import logging
import argparse
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
import webdataset as wds

# Import local pipeline components
from model_factory import build_model, DINO_Model_Config
from metrics import BTLMetrics
from dataset import IMG_MEAN, IMG_STD

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

KITTI_TO_BTL = {"Car": 1, "Van": 1, "Pedestrian": 2, "Person_sitting": 2, "Truck": 3}

def extract_and_prepare_10_samples(tar_path: Path, target_size: tuple[int, int]):
    """Extracts 10 images containing at least one car and prepares them for training."""
    dataset = wds.WebDataset(str(tar_path))
    samples = []
    
    target_h, target_w = target_size
    
    log.info(f"Scanning {tar_path} for 10 car-bearing samples...")
    for raw_sample in dataset:
        # 1. Decode Image
        img = Image.open(io.BytesIO(raw_sample["rgb.png"])).convert("RGB")
        orig_w, orig_h = img.size
        
        # 2. Decode Annotations
        try:
            ann = json.loads(raw_sample["ann.json"])
        except (json.JSONDecodeError, TypeError):
            continue

        # Season 2: Standardized BTL shards are 1=Car, 2=Ped, 3=Truck.
        # Normalize: handle single-dict RDS vs list-style COCO
        if isinstance(ann, dict):
            if "annotations" in ann:
                ann = ann["annotations"]
            else:
                ann = [ann]
        elif not isinstance(ann, list):
            continue

        btl_boxes = []
        btl_labels = []
        
        for a in ann:
            if not isinstance(a, dict): 
                continue
                
            # RDS/Synscapes labels in standardized shards use 1, 2, 3 directly or 'category_id'
            cat = a.get("category_id")
            if cat is None:
                continue
            
            # Map if it's a string name, else use directly if it's in our allowed set [1, 2, 3]
            if isinstance(cat, str):
                btl_cat = KITTI_TO_BTL.get(cat)
            else:
                btl_cat = cat if cat in [1, 2, 3] else None

            if btl_cat is not None:
                bbox = a.get("bbox", []) # [x, y, w, h]
                if len(bbox) >= 4:
                    btl_boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
                    btl_labels.append(btl_cat)
        
        # Filter: Must have at least one car (Label 1)
        if 1 not in btl_labels:
            continue
            
        # 3. Apply Resizing & Letterboxing (Clone dataset.py logic exactly)
        ratio = min(target_w / orig_w, target_h / orig_h)
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        img_resized = img.resize((new_w, new_h), Image.BILINEAR)
        img_final = Image.new("RGB", (target_w, target_h), (128, 128, 128))
        dx, dy = (target_w - new_w) // 2, (target_h - new_h) // 2
        img_final.paste(img_resized, (dx, dy))
        
        # Transform image
        img_np = np.array(img_final, dtype=np.float32) / 255.0
        img_t = TF.normalize(torch.from_numpy(img_np).permute(2, 0, 1), IMG_MEAN, IMG_STD)
        
        # Scale Boxes
        scaled_boxes = []
        for box in btl_boxes:
            x1 = box[0] * ratio + dx
            y1 = box[1] * ratio + dy
            x2 = box[2] * ratio + dx
            y2 = box[3] * ratio + dy
            # Clip to bounds
            scaled_boxes.append([
                max(0, min(target_w, x1)), max(0, min(target_h, y1)),
                max(0, min(target_w, x2)), max(0, min(target_h, y2))
            ])
            
        # 4. Immediate Diagnostic Print (as requested)
        fname = raw_sample.get("__key__", "unknown")
        log.info(f"[GT_LOAD_TIME] Key: {fname} | Orig: {orig_w}x{orig_h} | Target: {target_w}x{target_h} | dx={dx}, dy={dy}, ratio={ratio:.4f}")
        for i, (rb, sb) in enumerate(zip(btl_boxes, scaled_boxes)):
            if btl_labels[i] == 1:
                log.info(f"   - CAR: Raw {rb} -> Scaled {sb}")

        samples.append({
            "image": img_t,
            "boxes": torch.tensor(scaled_boxes, dtype=torch.float32),
            "labels": torch.tensor(btl_labels, dtype=torch.int64)
        })
        
        if len(samples) >= 10:
            break
            
    return samples

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--arch", type=str, default="faster_rcnn")
    parser.add_argument("--level", type=str, default="L1")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Selection & Load time diagnostic
    level_to_cohort = {"L1": "synscapes", "L2": "urbansyn", "L3": "realdrivesim"}
    cohort = level_to_cohort.get(args.level, "synscapes")
    data_path = Path(args.data_dir) / "cache" / "btl" / "phase0_final" / cohort
    tar_files = list(data_path.glob("*.tar"))
    if not tar_files:
        log.error(f"No tar files found in {data_path}")
        return

    # Image Size (1280x384 Panoramic)
    target_size = (384, 1280) 
    samples = extract_and_prepare_10_samples(tar_files[0], target_size)
    if len(samples) < 10:
        log.error(f"Could only find {len(samples)} car samples in {tar_files[0]}")
        return

    # 2. Build Model (Single GPU, Local)
    model = build_model(args.arch, pretrained=True).to(device)
    
    if args.arch == "faster_rcnn":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0001)
        epochs = args.epochs
    else:
        # AdamW with Scaled LRs for DINO overfit
        # split params for strategic LR loading
        bb_params = list(model.model.backbone.parameters()) if hasattr(model, "model") else []
        bb_ids = {id(p) for p in bb_params}
        other_params = [p for p in model.parameters() if id(p) not in bb_ids]
        
        param_groups = [
            {"params": bb_params,    "lr": DINO_Model_Config.BB_LR_BASE},
            {"params": other_params, "lr": DINO_Model_Config.HEAD_LR_BASE},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0001)
        epochs = args.epochs * 3 # DINO optimized to 150 epochs for ultra-fast verification (~10-15 mins)
    
    # 3. Training Loop (Overfit)
    log.info(f"Starting OVERFIT training for {epochs} epochs ({args.arch} @ {args.level})...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for s in samples:
            images = s["image"].to(device).unsqueeze(0) # Model expects Tensor batch
            targets = [{"boxes": s["boxes"].to(device), "labels": s["labels"].to(device)}]
            
            optimizer.zero_grad()
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()
        
        if (epoch + 1) % 10 == 0:
            log.info(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/10:.4f}")

    # 4. Final Evaluation & Spatial Forensic
    log.info("Performing final Spatial Forensic...")
    model.eval()
    metrics = BTLMetrics(device)
    
    with torch.no_grad():
        for i, s in enumerate(samples):
            images = s["image"].to(device).unsqueeze(0)
            preds = model(images)
            
            # Print side-by-side
            gt_boxes = s["boxes"].tolist()
            pred_boxes = preds[0]["boxes"].cpu().tolist()
            pred_scores = preds[0]["scores"].cpu().tolist()
            
            log.info(f"\n[FORENSIC] Image {i} Results:")
            log.info(f"   GT Boxes: {gt_boxes}")
            if len(pred_boxes) > 0:
                # Show top 3 predictions
                for j in range(min(3, len(pred_boxes))):
                    log.info(f"   PRED {j} (Score {pred_scores[j]:.3f}): {[round(c, 2) for c in pred_boxes[j]]}")
            else:
                log.info("   PRED: ZERO DETECTIONS")
                
            metrics.update(preds, [{"boxes": s["boxes"].to(device), "labels": s["labels"].to(device)}])
            
    final_results = metrics.compute()
    log.info(f"\nFinal Overfit mAP@50: {final_results['mAP50']:.4f}")
    if final_results['mAP50'] > 0.5:
        log.info("SUCCESS: Coordinate system is valid and learnable.")
    else:
        log.error("FAILURE: Coordinate system mismatch detected. Inspect the boxes above for scaling/offset patterns.")

if __name__ == "__main__":
    main()
