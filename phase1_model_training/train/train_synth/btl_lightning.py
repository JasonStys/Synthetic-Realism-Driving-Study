# -*- coding: utf-8 -*-
"""
btl_lightning.py — BTL Phase 1: Synthetic Foundation (Lightning Engine)

Stable framework for distributed DDP training. Implements:
  1. Manual Optimization (NaN-shield preservation)
  2. BTLMetrics Sync (mAP/F1 across GPUs)
  3. sim-to-real architectural stubs for UDA
  4. Precise HPC Checkpointing
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Any

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from lightning.pytorch.loggers import TensorBoardLogger

from dataset import make_loader, RealValDataset, _collate_real
from model_factory import build_model, DomainDiscriminator, NUM_CLASSES, nested_tensor_from_tensor_list
from metrics import BTLMetrics
from augment import DetectionAugment

log = logging.getLogger("lightning.pytorch")

# ---------------------------------------------------------------------------
# Lightning Module
# ---------------------------------------------------------------------------

class BTLLightningModule(L.LightningModule):
    def __init__(self, cfg: dict, arch: str, level: str):
        super().__init__()
        # Season 2 HPC Stability: Use Tensor Cores for medium precision
        torch.set_float32_matmul_precision('medium')
        
        self.save_hyperparameters()
        self.cfg = cfg
        self.arch = arch
        self.level = level
        self.automatic_optimization = False # Season 2 Strategy

        # Core Detector
        self.model = build_model(arch, pretrained=True, freeze_backbone=cfg.get("model", {}).get("freeze_backbone", True))
        
        # Season 2: Nitro Scaler (Turbo-Pilot)
        # Forces 800px max for sub-10 minute turnaround during pilots
        self.max_size = 800 if self.cfg.get("pilot_mode", False) else None
        
        if self.max_size:
            if hasattr(self.model, "transform"): # Faster R-CNN
                self.model.transform.max_size = self.max_size
                self.model.transform.min_size = (320, 400, 480, 560, 640)
            elif hasattr(self.model, "max_size"): # DINO (our wrapper)
                self.model.max_size = self.max_size
        
        # UDA Stub: Adversarial Domain Classifier
        # Pooled features: 256 for FPN (Faster R-CNN), 384 for DINO
        in_feat = 384 if arch == "dino" else 256
        self.domain_discriminator = DomainDiscriminator(in_feat)
        
        # Metrics (Lazy initialization to ensure correct GPU device)
        self.metrics = None
        self.stability_counter = 0
        
        # Season 2 Detection Audit buffers
        self.audit_counts = []
        self.audit_scores = []
        self.audit_giou = []
        self.val_predictions = []
        
        # Zero-shot Testing Buffers
        self.test_metrics_kitti = None
        self.test_metrics_cityscapes = None
        self.test_metrics_bdd100k = None
        self.test_predictions_kitti = []
        self.test_predictions_cityscapes = []
        self.test_predictions_bdd100k = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        # Unpack Modernized Collate: (List[Tensors], List[Dicts])
        images, targets = batch
        
        # Empty batch guard: prevent IndexError on images[0]
        if not images or not targets:
            return None
            
        for t in targets:
            if "boxes" in t and len(t["boxes"]) > 0:
                valid_idx = (t["boxes"][:, 2] > t["boxes"][:, 0]) & (t["boxes"][:, 3] > t["boxes"][:, 1])
                t["boxes"] = t["boxes"][valid_idx]
                t["labels"] = t["labels"][valid_idx]
        
        # Manual Optimization Loop
        opts = self.optimizers()
        opt_detector = opts[0]
        opt_discriminator = opts[1] if len(opts) > 1 else None
        
        # Ensure metrics are initialized on the correct device
        if self.metrics is None:
            self.metrics = BTLMetrics(num_gpus=self.trainer.world_size).to(self.device)
        
        # 1. Main Detector Pass (with NaN protection)
        try:
            if self.arch == "dino" and not isinstance(images[0], list):
                # Convert List[Tensor] to NestedTensor (tensors + mask)
                images = nested_tensor_from_tensor_list(images)
            
            outputs = self.model(images, targets=targets)
            if isinstance(outputs, dict):
                loss = sum(v for v in outputs.values() if isinstance(v, torch.Tensor) and v.requires_grad)
            else:
                loss = outputs
        except (ValueError, RuntimeError) as e:
            log.warning(f"[STABILITY] Rank {self.global_rank} detected collapse: {e}")
            outputs = None
            loss = torch.tensor(float('nan'), device=self.device)

        # 2. Safety: Skip NaNs (Lightning handles non-finite loss natively, but we track skips)
        if not torch.isfinite(loss):
            self.stability_counter += 1
            # DDP Safety: Create a dummy loss connected to the graph to prevent ALLREDUCE deadlocks
            loss = sum(p.sum() for p in self.model.parameters() if p.requires_grad) * 0.0

        # 4. Detector Update (Manual Accumulation Logic)
        accum_steps = self.cfg.get("training", {}).get("grad_accum_steps", 1)
        loss = loss / accum_steps
        self.manual_backward(loss)
        
        # Season 2 Hardening: Only step when we reach the accumulation threshold
        accum_steps = self.cfg["training"].get("grad_accum_steps", 1)
        if (batch_idx + 1) % accum_steps == 0:
            self.clip_gradients(opt_detector, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
            opt_detector.step()
            opt_detector.zero_grad()
            # Manual optimization requires explicit scheduler stepping
            sch = self.lr_schedulers()
            if sch is not None:
                if isinstance(sch, list): sch = sch[0]
                sch.step()

        # 5. Domain Adaptation (UDA) Pass - Structural Implementation
        if opt_discriminator:
            # Note: For synthetic-only runs, this is a diagnostic stub.
            # In Phase 2, this will consume target (real) images from a separate loader.
            # For now, we log the readiness state to satisfy 'image to image' reporting.
            self.log("val/classification/domain_acc", 0.0, on_epoch=True, sync_dist=True)
            self.log("train/classification/loss_uda", 0.0, on_epoch=True, sync_dist=True)

        # 6. Telemetry: Granular Loss Tracking
        if hasattr(images, "tensors"):
            b_size = images.tensors.shape[0]
        elif isinstance(images, (list, tuple)):
            b_size = len(images)
        else:
            b_size = getattr(images, "shape", [1])[0]
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=b_size)
        
        if isinstance(outputs, dict):
            for k, v in outputs.items():
                if "loss" in k:
                    # Categorize losses for the report
                    category = "regression" if any(x in k for x in ["box", "giou", "iou"]) else "classification"
                    self.log(f"train/{category}/{k}", v, on_step=False, on_epoch=True, sync_dist=True, batch_size=b_size)
        
        # [HEARTBEAT] Execution Mandate
        if self.trainer.is_global_zero and batch_idx % 10 == 0:
            avg_loss = loss.item() if loss is not None else 0.0
            print(f"[HEARTBEAT] Batch {batch_idx}/{self.trainer.num_training_batches} - Loss: {avg_loss:.4f}")
            sys.stdout.flush()

        return loss

    def on_train_epoch_end(self):
        """Print readable telemetry summary."""
        sch = self.lr_schedulers()
        if sch is not None:
            if isinstance(sch, list): sch = sch[0]
            curr_lr = sch.get_last_lr()[0]
        else:
            curr_lr = self.cfg["training"]["lr"]

        if self.trainer.is_global_zero:
            # High-visibility telemetry block for HPC .out files
            print("\n" + "="*80)
            print(f"[EPOCH {self.current_epoch} COMPLETE] Telemetry Summary")
            print(f"  - Learning Rate  : {curr_lr:.6f}")
            print(f"  - Stability Skips: {self.stability_counter}")
            print("="*80 + "\n")

    def validation_step(self, batch, batch_idx):
        if self.metrics is None:
            # Fix: Pass world_size (int) and move to device
            self.metrics = BTLMetrics(num_gpus=self.trainer.world_size).to(self.device)
        images, targets = batch
        
        # 1. Validation Shield (Empty batch skip)
        if images is None or len(images) == 0:
            return None
            
        for t in targets:
            if "boxes" in t and len(t["boxes"]) > 0:
                valid_idx = (t["boxes"][:, 2] > t["boxes"][:, 0]) & (t["boxes"][:, 3] > t["boxes"][:, 1])
                t["boxes"] = t["boxes"][valid_idx]
                t["labels"] = t["labels"][valid_idx]

        # Validation uses global images only
        if isinstance(images[0], (list, tuple)):
            # DINO Multi-crop: Take the first (global) crop for all samples in batch
            val_images = [img[0] for img in images]
        else:
            # Faster R-CNN or standard: Keep the full RGB tensor
            val_images = images
            
        if self.arch == "dino":
            val_images = nested_tensor_from_tensor_list(val_images)

        outputs = self.model(val_images)
        
        # Season 2: DINO Coordinate Hardening (normalized [cx,cy,w,h] to absolute [x1,y1,x2,y2])
        if self.arch == "dino" and outputs:
            if hasattr(val_images, "tensors"):
                H, W = val_images.tensors.shape[-2:]
            else:
                H, W = val_images[0].shape[-2:]
            for out in outputs:
                if "boxes" in out and len(out["boxes"]) > 0:
                    cx, cy, w, h = out["boxes"].unbind(-1)
                    out["boxes"] = torch.stack([
                        (cx - 0.5 * w) * W,
                        (cy - 0.5 * h) * H,
                        (cx + 0.5 * w) * W,
                        (cy + 0.5 * h) * H
                    ], dim=-1)

        if len(outputs) > 0 and "scores" in outputs[0]:
            max_score = outputs[0]["scores"].max().item() if len(outputs[0]["scores"]) > 0 else 0.0
            num_boxes = len(outputs[0]["scores"])
            print(f"[X-RAY TRACKER] Val Batch | Max Confidence: {max_score:.4f} | Boxes Predicted: {num_boxes}")

        # [DETECTION_AUDIT] Raw Data Collection (Season 2)
        if outputs:
            import sys
            # outputs is List[Dict]
            for i, out in enumerate(outputs):
                boxes = out.get("boxes", torch.zeros((0,4)))
                scores = out.get("scores", torch.zeros(0))
                labels = out.get("labels", torch.zeros(0))
                
                self.audit_counts.append(float(len(boxes)))
                if len(scores) > 0:
                    self.audit_scores.append(float(scores[:10].mean()))
                else:
                    self.audit_scores.append(0.0)
                    
                # GIoU tracking (approximate for top boxes)
                target_boxes = targets[i]["boxes"]
                if len(boxes) > 0 and len(target_boxes) > 0:
                    # simplistic IoU/GIoU proxy for monitoring
                    from torchvision.ops import box_iou
                    ious = box_iou(boxes[:len(target_boxes)], target_boxes)
                    if ious.numel() > 0:
                        self.audit_giou.append(float(ious.max(dim=1)[0].mean()))
                
                # JSON Export prep
                img_id = targets[i].get("meta", {}).get("image_id", f"img_{batch_idx}_{i}")
                self.val_predictions.append({
                    "image_id": str(img_id),
                    "pred_boxes": boxes.detach().cpu().numpy().tolist(),
                    "pred_scores": scores.detach().cpu().numpy().tolist(),
                    "pred_labels": labels.detach().cpu().numpy().tolist(),
                    "gt_boxes": target_boxes.detach().cpu().numpy().tolist(),
                    "gt_labels": targets[i]["labels"].detach().cpu().numpy().tolist()
                })

            # Intermediate Pilot Feedback (Every 10 batches)
            if self.cfg.get("pilot_mode", False) and self.trainer.is_global_zero and batch_idx % 10 == 0:
                recent_conf = self.audit_scores[-1] if self.audit_scores else 0
                recent_cnt = self.audit_counts[-1] if self.audit_counts else 0
                print(f"  [PILOT_LIVE] Step {batch_idx}: Boxes={int(recent_cnt)}, Top-10 Conf={recent_conf:.3f}")
                sys.stdout.flush()

            # [DINO_PIXEL_DEBUG] Execution Mandate
            if outputs and self.trainer.is_global_zero and batch_idx % 10 == 0:
                for i, out in enumerate(outputs):
                    h, w = val_images.tensors.shape[-2:] if hasattr(val_images, "tensors") else val_images[i].shape[-2:]
                    top_box = out["boxes"][0].tolist() if len(out["boxes"]) > 0 else [0,0,0,0]
                    print(f"  [DINO_PIXEL_DEBUG] Img {i} ({w}x{h}): Top Box {top_box}")
                sys.stdout.flush()

            preds = outputs
            if batch_idx == 0:
                print("\n=== RUNTIME TENSOR AUDIT ===")
                img_tensor = images[0] if isinstance(images, list) else images.tensors[0] if hasattr(images, 'tensors') else images[0]
                print(f"IMAGE STATE  | Shape: {img_tensor.shape}, Min Pixel: {img_tensor.min().item():.3f}, Max Pixel: {img_tensor.max().item():.3f}")
                print(f"TARGET BOXES | Shape: {targets[0]['boxes'].shape}, Min: {targets[0]['boxes'].min().item():.3f}, Max: {targets[0]['boxes'].max().item():.3f}")
                print(f"TARGET LABELS| {targets[0]['labels'].unique().tolist()}")
                if "orig_size" in targets[0]:
                    print(f"TARGET META  | orig_size: {targets[0]['orig_size'].tolist()}")
                print(f"PRED BOXES   | Shape: {preds[0]['boxes'].shape}, Min: {preds[0]['boxes'].min().item():.3f}, Max: {preds[0]['boxes'].max().item():.3f}")
                print(f"PRED LABELS  | {preds[0]['labels'].unique().tolist()}")
                if "scores" in preds[0]:
                    print(f"PRED SCORES  | Min: {preds[0]['scores'].min().item():.3f}, Max: {preds[0]['scores'].max().item():.3f}")
                print("============================\n")
            self.metrics.update(outputs, targets)

    def on_validation_epoch_end(self):
        # Synchronized mAP calculation
        if self.metrics is None:
            return
        summary = self.metrics.compute()
        
        # 1. Flatten and log to TensorBoard/CSV
        for category, metrics in summary.items():
            if isinstance(metrics, dict):
                for k, v in metrics.items():
                    self.log(f"val/{category}/{k}", v, on_epoch=True, sync_dist=True)
            else:
                self.log(f"val/{category}", metrics, on_epoch=True, sync_dist=True)
        
        # 2. High-Visibility Console Performance Table
        if self.trainer.is_global_zero:
            # Calculate Audit Stats
            avg_det = sum(self.audit_counts) / len(self.audit_counts) if self.audit_counts else 0
            avg_conf = sum(self.audit_scores) / len(self.audit_scores) if self.audit_scores else 0
            avg_giou = sum(self.audit_giou) / len(self.audit_giou) if getattr(self, "audit_giou", []) else 0.0

            print("\n" + "="*50)
            print(f" PERFORMANCE LEADERBOARD (Epoch {self.current_epoch})")
            print("="*50)
            
            print("\n [CLASSIFICATION HEAD]")
            cls = summary.get("classification", {})
            print(f"  - mAP@50:95 (COCO)   : {cls.get('mAP_50_95', 0.0):.4f}")
            print(f"  - mAP@50 (Global)    : {cls.get('mAP50', 0.0):.4f}")
            print(f"  - Car AP@50        : {cls.get('AP50_car', 0.0):.4f}")
            print(f"  - Pedestrian AP@50 : {cls.get('AP50_pedestrian', 0.0):.4f}")
            
            print("\n [REGRESSION HEAD]")
            reg = summary.get("regression", {})
            print(f"  - mAP@70 (Strict)    : {reg.get('mAP70', 0.0):.4f}")
            print(f"  - mAP@60             : {reg.get('mAP60', 0.0):.4f}")

            print("\n [DETECTION_AUDIT]")
            print(f"  - Avg Detections/Img: {avg_det:.2f}")
            print(f"  - Top-10 Confidence : {avg_conf:.4f}")
            print(f"  - Top-10 GIoU Proxy : {avg_giou:.4f}")
            
            # JSON Export
            import json, os
            export_dir = "/data/users/zartm001/results/val_predictions"
            os.makedirs(export_dir, exist_ok=True)
            export_path = os.path.join(export_dir, f"epoch_{self.current_epoch}.json")
            os.makedirs(os.path.dirname(export_path), exist_ok=True)
            with open(export_path, "w") as f:
                json.dump(self.val_predictions, f)
            print(f"\n[EXPORT] Saved predictions for epoch {self.current_epoch} to {export_path}")
            
        # 3. HPC Sync Shield: Prevent rank desynchronization crash
        self.trainer.strategy.barrier()
        print("="*50 + "\n")

        # Stability telemetry
        self.log("hw/stability_skips", float(self.stability_counter), on_epoch=True, sync_dist=True)
        # HPC Sync Shield (Execution Mandate): Force consensus before epoch transition
        if dist.is_initialized():
            dist.barrier()
            
        self.metrics.reset()
        self.audit_counts = []
        self.audit_scores = []
        self.audit_giou = []
        self.val_predictions = []

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        metrics_list = [self.test_metrics_kitti, self.test_metrics_cityscapes, self.test_metrics_bdd100k]
        if metrics_list[dataloader_idx] is None:
            metrics_list[dataloader_idx] = BTLMetrics(num_gpus=self.trainer.world_size).to(self.device)
            if dataloader_idx == 0: self.test_metrics_kitti = metrics_list[dataloader_idx]
            elif dataloader_idx == 1: self.test_metrics_cityscapes = metrics_list[dataloader_idx]
            elif dataloader_idx == 2: self.test_metrics_bdd100k = metrics_list[dataloader_idx]
        current_metrics = metrics_list[dataloader_idx]

            
        images, targets = batch
        if images is None or len(images) == 0:
            return None
            
        for t in targets:
            if "boxes" in t and len(t["boxes"]) > 0:
                valid_idx = (t["boxes"][:, 2] > t["boxes"][:, 0]) & (t["boxes"][:, 3] > t["boxes"][:, 1])
                t["boxes"] = t["boxes"][valid_idx]
                t["labels"] = t["labels"][valid_idx]

        if isinstance(images[0], (list, tuple)):
            test_images = [img[0] for img in images]
        else:
            test_images = images
            
        if self.arch == "dino":
            test_images = nested_tensor_from_tensor_list(test_images)

        outputs = self.model(test_images)
        
        # Season 2: DINO Coordinate Hardening (normalized [cx,cy,w,h] to absolute [x1,y1,x2,y2])
        if self.arch == "dino" and outputs:
            if hasattr(test_images, "tensors"):
                H, W = test_images.tensors.shape[-2:]
            else:
                H, W = test_images[0].shape[-2:]
            for out in outputs:
                if "boxes" in out and len(out["boxes"]) > 0:
                    cx, cy, w, h = out["boxes"].unbind(-1)
                    out["boxes"] = torch.stack([
                        (cx - 0.5 * w) * W,
                        (cy - 0.5 * h) * H,
                        (cx + 0.5 * w) * W,
                        (cy + 0.5 * h) * H
                    ], dim=-1)
        preds = outputs
        if batch_idx == 0:
            print("\n=== RUNTIME TENSOR AUDIT ===")
            img_tensor = images[0] if isinstance(images, list) else images.tensors[0] if hasattr(images, 'tensors') else images[0]
            print(f"IMAGE STATE  | Shape: {img_tensor.shape}, Min Pixel: {img_tensor.min().item():.3f}, Max Pixel: {img_tensor.max().item():.3f}")
            print(f"TARGET BOXES | Shape: {targets[0]['boxes'].shape}, Min: {targets[0]['boxes'].min().item():.3f}, Max: {targets[0]['boxes'].max().item():.3f}")
            print(f"TARGET LABELS| {targets[0]['labels'].unique().tolist()}")
            if "orig_size" in targets[0]:
                print(f"TARGET META  | orig_size: {targets[0]['orig_size'].tolist()}")
            print(f"PRED BOXES   | Shape: {preds[0]['boxes'].shape}, Min: {preds[0]['boxes'].min().item():.3f}, Max: {preds[0]['boxes'].max().item():.3f}")
            print(f"PRED LABELS  | {preds[0]['labels'].unique().tolist()}")
            if "scores" in preds[0]:
                print(f"PRED SCORES  | Min: {preds[0]['scores'].min().item():.3f}, Max: {preds[0]['scores'].max().item():.3f}")
            print("============================\n")

        current_metrics.update(outputs, targets)
        
        if outputs:
            for i, out in enumerate(outputs):
                boxes = out.get("boxes", torch.zeros((0,4)))
                scores = out.get("scores", torch.zeros(0))
                labels = out.get("labels", torch.zeros(0))
                target_boxes = targets[i]["boxes"]
                
                img_id = targets[i].get("meta", {}).get("image_id", f"img_{batch_idx}_{i}")
                
                dataset_name = ["KITTI", "Cityscapes", "BDD100K"][dataloader_idx]
                pred_dict = {
                    "image_id": str(img_id),
                    "dataset": dataset_name,
                    "pred_boxes": boxes.detach().cpu().numpy().tolist(),
                    "pred_scores": scores.detach().cpu().numpy().tolist(),
                    "pred_labels": labels.detach().cpu().numpy().tolist(),
                    "gt_boxes": target_boxes.detach().cpu().numpy().tolist(),
                    "gt_labels": targets[i]["labels"].detach().cpu().numpy().tolist()
                }
                
                if dataloader_idx == 0:
                    self.test_predictions_kitti.append(pred_dict)
                elif dataloader_idx == 1:
                    self.test_predictions_cityscapes.append(pred_dict)
                elif dataloader_idx == 2:
                    self.test_predictions_bdd100k.append(pred_dict)

    def on_test_epoch_end(self):
        metrics_list = [
            ("KITTI", self.test_metrics_kitti, self.test_predictions_kitti),
            ("Cityscapes", self.test_metrics_cityscapes, self.test_predictions_cityscapes),
            ("BDD100K", self.test_metrics_bdd100k, self.test_predictions_bdd100k)
        ]
        
        for dataset_name, metrics, predictions in metrics_list:
            if metrics is None: continue
            summary = metrics.compute()
            
            if self.trainer.is_global_zero:
                print("\n" + "="*50)
                print(f" {dataset_name.upper()} ZERO-SHOT TEST RESULTS ")
                print("="*50)
                cls = summary.get("classification", {})
                print(f"  - mAP@50:95 (COCO)   : {cls.get('mAP_50_95', 0.0):.4f}")
                print(f"  - mAP@50 (Global)    : {cls.get('mAP50', 0.0):.4f}")
                print(f"  - Car AP@50          : {cls.get('AP50_car', 0.0):.4f}")
                print(f"  - Pedestrian AP@50   : {cls.get('AP50_pedestrian', 0.0):.4f}")
                print(f"  - STRICT mAP         : {summary.get('overall', {}).get('mAP_KITTI_STRICT', 0.0):.4f}")
                
                import json, os
                export_dir = "/data/users/zartm001/results/test_predictions"
                os.makedirs(export_dir, exist_ok=True)
                export_path = os.path.join(export_dir, f"{self.arch}_{self.level}_{dataset_name.lower()}_predictions.json")
                os.makedirs(os.path.dirname(export_path), exist_ok=True)
                with open(export_path, "w") as f:
                    json.dump(predictions, f)
                print(f"\n[EXPORT] Saved {dataset_name} test predictions to {export_path}")
                
                history_path = os.path.join("/data/users/zartm001/results", "btl_history.json")
                if os.path.exists(history_path):
                    try:
                        with open(history_path, "r") as f:
                            history = json.load(f)
                        if "test_results" not in history:
                            history["test_results"] = {}
                        history["test_results"][dataset_name.lower()] = summary
                        os.makedirs(os.path.dirname(history_path), exist_ok=True)
                        with open(history_path, "w") as f:
                            json.dump(history, f, indent=2)
                    except Exception as e:
                        print(f"Failed to append to history json: {e}")
                
            metrics.reset()
            
        self.test_predictions_kitti = []
        self.test_predictions_cityscapes = []
        self.test_predictions_bdd100k = []

    def on_train_end(self):
        """Clean shutdown: Save final weights to persistent storage."""
        if self.trainer.is_global_zero:
            save_path = "/data/users/zartm001/weights/pilot_final_check.pth"
            os.makedirs("/data/users/zartm001/weights", exist_ok=True)
            # Save underlying model weights (Faster R-CNN or DINO)
            try:
                torch.save(self.model.state_dict(), save_path)
                print(f"\n[CLEAN SHUTDOWN] Final weights saved to {save_path}\n")
            except Exception as e:
                print(f"\n[WARNING] Failed to save final weights to {save_path}. Error: {e}\n")

    def configure_optimizers(self):
        base_lr = self.cfg["training"]["lr"]
        
        # Season 2: Specialized LR for Backbone (0.1x) vs Head (1.0x)
        # This is critical for DINO/Faster R-CNN stability on synthetic data
        backbone_params = []
        head_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        
        opt_detector = torch.optim.AdamW([
            {"params": backbone_params, "lr": base_lr * 0.1},
            {"params": head_params, "lr": base_lr}
        ], weight_decay=1e-4)
        
        opt_discriminator = torch.optim.Adam(
            self.domain_discriminator.parameters(),
            lr=1e-4
        )
        
        # Schedulers
        warmup_steps = 500
        # Manual total_steps: IterableDataset has no __len__, so we compute from known volume
        images_per_epoch = self.cfg.get("data", {}).get("volume", 7539)
        batch_size = self.cfg.get("training", {}).get("base_batch_size", 2)
        accum_steps = self.cfg.get("training", {}).get("grad_accum_steps", 1)
        epochs = self.cfg.get("experiment", {}).get("epochs", 100)
        total_steps = (images_per_epoch // batch_size // accum_steps) * epochs

        # 1. Linear Warmup (protects transformer heads from early explosion)
        warmup_sch = torch.optim.lr_scheduler.LinearLR(
            opt_detector, start_factor=0.001, end_factor=1.0, total_iters=warmup_steps
        )
        # 2. Main Decay
        main_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_detector, T_max=max(1, total_steps - warmup_steps)
        )
        
        combined_sch = torch.optim.lr_scheduler.SequentialLR(
            opt_detector, schedulers=[warmup_sch, main_sch], milestones=[warmup_steps]
        )
        
        sched = {
            "scheduler": combined_sch,
            "interval": "step",
            "frequency": 1,
            "name": "lr_detector"
        }
        
        return [opt_detector, opt_discriminator], [sched]

# ---------------------------------------------------------------------------
# Data Module
# ---------------------------------------------------------------------------

class BTLLightningDataModule(L.LightningDataModule):
    def __init__(self, cfg: dict, arch: str, level: str, tar_paths: list[str], subset_ratio: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.arch = arch
        self.level = level
        
        # Sort for determinism
        sorted_tars = sorted(tar_paths)
        
        # Season 2: Subset sampling for faster pilots
        if subset_ratio < 1.0:
            import random
            n = max(1, int(len(sorted_tars) * subset_ratio))
            sorted_tars = random.sample(sorted_tars, n)
            sorted_tars.sort()
            
        # 90/10 Split
        split_idx = max(1, int(len(sorted_tars) * 0.9))
        self.train_tars = sorted_tars[:split_idx]
        self.val_tars = sorted_tars[split_idx:]
        
        # Fallback if too few shards
        if len(self.val_tars) == 0:
            self.val_tars = self.train_tars
        
        
        # Season 2: Box-safe general augmentation (Strict Photometric-Only)
        self.augmenter = DetectionAugment()

    def train_dataloader(self):
        # Season 2: Production-grade data scaling
        # Resource Starvation Fix: Force num_workers=2 in pilot, 4 in production
        s_buf = 500 if not self.cfg.get("pilot_mode", False) else 0
        n_work = 4 if not self.cfg.get("pilot_mode", False) else 2
        
        return make_loader(
            self.train_tars,
            target_size=tuple(self.cfg["data"]["image_size"]),
            level=self.level,
            batch_size=self.cfg["training"]["base_batch_size"],
            num_workers=n_work,
            augmenter=self.augmenter,
            shuffle_buffer=s_buf,
            persistent_workers=False,
        )

    def val_dataloader(self):
        # Season 2: Match production worker scaling
        n_work = 4 if not self.cfg.get("pilot_mode", False) else 2
        
        return make_loader(
            self.val_tars,
            target_size=tuple(self.cfg["data"]["image_size"]),
            level=self.level,
            batch_size=self.cfg["training"]["base_batch_size"],
            num_workers=n_work,
            shuffle_buffer=100,
            persistent_workers=False,
        )

    def test_dataloader(self):
        from torch.utils.data import DataLoader
        
        # KITTI
        kitti_dataset = RealValDataset(
            coco_json=Path("/data/users/peter337/Datasets/real/kitti/val_coco.json"),
            image_root=Path("/data/users/peter337/Datasets/real/kitti/images"),
            target_size=tuple(self.cfg["data"]["image_size"])
        )
        loader_kitti = DataLoader(
            kitti_dataset, batch_size=self.cfg["training"]["base_batch_size"], 
            num_workers=2, collate_fn=_collate_real, shuffle=False
        )
        
        # Cityscapes
        cityscapes_dataset = RealValDataset(
            coco_json=Path("/data/users/peter337/Datasets/real/Cityscapes/leftImg8bit/val_coco.json"),
            image_root=Path("/data/users/peter337/Datasets/real/Cityscapes/leftImg8bit/val"),
            target_size=tuple(self.cfg["data"]["image_size"])
        )
        loader_cityscapes = DataLoader(
            cityscapes_dataset, batch_size=self.cfg["training"]["base_batch_size"], 
            num_workers=2, collate_fn=_collate_real, shuffle=False
        )
        
        # BDD100K
        bdd100k_dataset = RealValDataset(
            coco_json=Path("/data/users/peter337/Datasets/real/bdd100k/val_coco.json"),
            image_root=Path("/data/users/peter337/Datasets/real/bdd100k/images"),
            target_size=tuple(self.cfg["data"]["image_size"])
        )
        loader_bdd100k = DataLoader(
            bdd100k_dataset, batch_size=self.cfg["training"]["base_batch_size"], 
            num_workers=2, collate_fn=_collate_real, shuffle=False
        )
        
        return [loader_kitti, loader_cityscapes, loader_bdd100k]

# ---------------------------------------------------------------------------
# Main Launcher
# ---------------------------------------------------------------------------

def main():
    import yaml
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True)
    parser.add_argument("--level", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/protocol.yaml")
    parser.add_argument("--data_dir", type=str, default="Datasets")
    parser.add_argument("--subset_ratio", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Shard Discovery (Season 2: Data Dir fix)
    # Allows pointing to /data/users/X/Datasets or local workspace Datasets
    data_root = Path(args.data_dir)
    cohort = cfg["data"]["cohorts"][args.level]
    base_path = data_root / "cache" / "btl" / "phase0_final" / cohort["name"]
    tar_paths = [str(p) for p in base_path.glob("*.tar")]
    
    if not tar_paths:
        # Diagnostic fallback: check if we are already inside the cohort dir
        log.warning(f"No TAR shards found in {base_path}. Checking fallback...")
        tar_paths = [str(p) for p in Path(args.data_dir).glob("*.tar")]
        
    if not tar_paths:
        raise FileNotFoundError(f"No TAR shards found in {base_path} (Data Root: {data_root.resolve()})")

    # Init Lightning Components
    model = BTLLightningModule(cfg, args.arch, args.level)
    datamodule = BTLLightningDataModule(cfg, args.arch, args.level, tar_paths, subset_ratio=args.subset_ratio)
    
    lr_monitor = LearningRateMonitor(logging_interval="step")
    logger = TensorBoardLogger("tb_logs", name=f"pilot_{args.arch}_{args.level}")

    # Trainer Factory (Sprint Pilot - 200 Training Steps for mAP > 0.0)
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=200,
        limit_val_batches=50,
        num_sanity_val_steps=0,
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed" if cfg["training"]["amp"] else "32",
        enable_checkpointing=False, # Season 2: Bypass .pth saves for micro-pilots
        callbacks=[lr_monitor, BTLLoggerCallback(results_dir="results")],
        logger=logger,
        val_check_interval=1.0, 
        log_every_n_steps=10
    )

    trainer.fit(model, datamodule=datamodule)

# ---------------------------------------------------------------------------
# Reporting Callback
# ---------------------------------------------------------------------------

class BTLLoggerCallback(Callback):
    """
    Season 2 Production Telemetry:
    Saves a comprehensive JSON summary of accuracy history.
    """
    def __init__(self, results_dir="results"):
        super().__init__()
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.epoch_history = []

    def on_train_start(self, trainer, pl_module):
        import time
        self.start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return

        # Capture specific accuracy metrics for history
        metrics = trainer.callback_metrics
        
        # Season 2: Aggressive field extraction for leaderboard
        epoch_entry = {
            "epoch": trainer.current_epoch,
            "train_loss": float(metrics.get("train/loss_epoch", 0.0)),
            "val_mAP_50_95": float(metrics.get("val/classification/mAP_50_95", 0.0)),
            "val_mAP50": float(metrics.get("val/classification/mAP50", 0.0)),
            "val_loss_giou": float(metrics.get("val/regression/loss_giou", 0.0)),
            "per_class": {
                "car": float(metrics.get("val/classification/AP50_car", 0.0)),
                "pedestrian": float(metrics.get("val/classification/AP50_pedestrian", 0.0)),
                "truck": float(metrics.get("val/classification/AP50_truck", 0.0))
            }
        }
        self.epoch_history.append(epoch_entry)
        
        # Save incremental history
        tag = f"{pl_module.arch}_{pl_module.level}"
        hist_path = self.results_dir / f"{tag}_history.json"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(hist_path, "w") as f:
            json.dump(self.epoch_history, f, indent=2)

    def on_train_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            tag = f"{pl_module.arch}_{pl_module.level}"
            
            import time
            total_seconds = time.time() - getattr(self, "start_time", time.time())
            gpu_hours = (total_seconds / 3600.0) * trainer.world_size
            
            # Final accuracy summary
            summary = {
                "run_tag": tag,
                "arch": pl_module.arch,
                "level": pl_module.level,
                "status": "COMPLETED",
                "training_time_seconds": total_seconds,
                "gpu_hours": gpu_hours,
                "best_mAP50": max([h["val_mAP50"] for h in self.epoch_history]) if self.epoch_history else 0.0,
                "epoch_history": self.epoch_history,
                "config": {
                    "lr": pl_module.cfg["training"].get("lr", 1e-4),
                    "batch_size": pl_module.cfg["training"].get("base_batch_size", 4),
                    "pilot_mode": pl_module.cfg.get("pilot_mode", False)
                }
            }
            
            sum_path = self.results_dir / f"{tag}_summary.json"
            sum_path.parent.mkdir(parents=True, exist_ok=True)
            with open(sum_path, "w") as f:
                json.dump(summary, f, indent=2)
                
            print(f"\n[REPORT] Final accuracy telemetry saved to {sum_path}")
        
        # 4. Final Sync Shield: Ensure all ranks wait for the IO master
        trainer.strategy.barrier()

if __name__ == "__main__":
    main()
