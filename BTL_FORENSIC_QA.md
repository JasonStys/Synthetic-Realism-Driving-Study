# BTL++ Forensic Q&A
**Principal AI Forensic Engineer**  
**Date:** 2026-04-06

---

## Q1: How does Dataset Style Inversion help the BTL++ protocol?

### Context
Dataset Style Inversion (DSI) is a **Phase 2** technique (see `phase2_generative/docs/DSI_L4_PROTOCOL.md`).

### The Problem
- **L3 (RealDriveSim)** is adversarial: synthetic yet realistic
- Real-world data (KITTI, Cityscapes, BDD100K) has different **visual statistics**: color grading, lighting, compression artifacts
- Domain gap at ~62.9% mAP50 (with LiDAR fusion) persists even after Stage 1 + Stage 2 adaptation
- Standard Mixup regularization during Stage 1 is insufficient for bridging this gap

### DSI Solution
DSI learns a **style token S*** from RealDriveSim adverse weather that, when applied to Synscapes/UrbanSyn renders, stylizes them to match real-world appearance:

```
S* = argmin_S   E || ε - ε_θ(z_t, t, C_i(y_S)) ||²₂

Where:
  S     = placeholder token (learnable embedding)
  ε     = diffusion model noise prediction
  z_t   = latent at timestep t
  C_i   = CLIP encoder for condition i
  y_S   = input image (from Synscapes/UrbanSyn)
```

### Integration into BTL++
1. **Stage 1 (Synthetic Foundation):** Train on L1/L2/L3 as-is (no DSI yet)
2. **Phase 2 DSI Inversion:** Learn S* from RealDriveSim style corpus (3,000 steps)
3. **L4 Generative Cohort:** Generate 7,539 new images by:
   - Sampling from Stable Diffusion v1.5
   - Conditioning on `<rds-style> [class] inside [Places365 background]`
   - Using Grounding DINO for auto-annotation
   - Result: L4 cohort that bridges L3 and real data **without manual labels**

4. **Stage 1 Extended (L4):** Optional: retrain foundation on L1+L2+L3+L4 for 100 epochs
5. **Stage 2 (396 → 552 configs):** Adapt all foundations (including L4) across real datasets and increments

### Why It Helps
- **Reduces annotation burden:** 7,539 labels via Grounding DINO (cheap), not manual
- **Bridges domain gap:** Stylized synthetic data closer to real distribution
- **Enables joint training:** L3+L4 foundation may achieve higher Informational ROI than L3 alone
- **Hypothesis testable:** Wilcoxon signed-rank test (p < 0.05) comparing DSI (L4) vs LiDAR (L3+fusion)

### Reference
```yaml
# phase1_model_training/configs/protocol.yaml:87-117
dsi:
  base_model: "runwayml/stable-diffusion-v1-5"
  placeholder_token: "<rds-style>"
  steps: 3000
  lr: 5.0e-4
  batch_size: 4

l4_generative:
  images_per_class: 2513         # 3 × 2513 = 7539 (matches BTL volume)
  annotation_method: grounding_dino
  annotation_threshold: 0.30
```

---

## Q2: What are the specific 3 classes in the Golden Trio?

### The Classes
```python
# _CLASS_IDS mapping (universal across all training)
_CLASS_IDS = {1: 0, 2: 1, 3: 2}

# Expanded
1 (COCO)  →  0 (training)  →  "car"        — 4-wheeled vehicles
2 (COCO)  →  1 (training)  →  "pedestrian" — humans on foot / cyclists
3 (COCO)  →  2 (training)  →  "truck"      — commercial vehicles (buses, lorries, HGVs)
```

### Why "Golden Trio"?
These three classes are the **semantic core** of autonomous perception:
- **Car:** High volume, high confidence (easy detection)
- **Pedestrian:** Safety-critical, lower confidence, highest per-class F1 weight (60%+ pivot in protocols)
- **Truck:** Harder than car (larger bboxes, fewer samples), critical for commercial scenarios

### Enforcement Across All Systems

**1. Models (models.py:22)**
```python
NUM_CLASSES = 3
# All 4 architectures initialized with nc=3:
# - YOLOv8: Detect head cv3 produces 3-class logits
# - YOLOv10: Same as v8
# - Faster R-CNN: roi_heads.box_predictor = FastRCNNPredictor(in_features, 3+1)
# - DINO: num_classes=3 hardcoded
```

**2. Data Loaders (dataset.py & btl_stage1_pilot.py)**
```python
_CLASS_IDS = {1: 0, 2: 1, 3: 2}
# Silent-bus guard: unknown categories skipped
if cat not in _CLASS_IDS:
    continue
```

**3. Metrics (metrics.py:18-19)**
```python
CLASS_NAMES = ["car", "pedestrian", "truck"]
PEDESTRIAN_IDX = 1
# Pedestrian F1 tracked separately for pivot alerts
```

**4. Annotations (COCO JSON)**
```json
{
  "categories": [
    {"id": 1, "name": "car"},
    {"id": 2, "name": "pedestrian"},
    {"id": 3, "name": "truck"}
  ],
  "annotations": [
    {"image_id": 123, "category_id": 1, "bbox": [100, 200, 250, 300]},
    ...
  ]
}
```

### Scale Distribution (Per Level)
From Phase 0 standardization:

| Level | Median bbox (px²) | Car | Pedestrian | Truck |
|-------|-------------------|-----|------------|-------|
| L1 (Synscapes) | ~3,632 | 65% | 20% | 15% |
| L2 (UrbanSyn) | ~3,632 | 62% | 22% | 16% |
| L3 (RealDriveSim) | ~3,632 | 58% | 28% | 14% |

**Note:** L3 pedestrian concentration (~28%) drives the **Pedestrian Pivot ≥ 60% F1** requirement across all models.

### Wilcoxon Test Constraint (Phase 2)
```yaml
# protocol.yaml:127-128
rejection_criterion: >
  p < 0.05, Wilcoxon signed-rank across 4 architectures,
  >=3 consecutive increments [per class]
```

This ensures that any gain (e.g., DSI vs LiDAR) must hold **independently** for each class, preventing a car-heavy bias from masking pedestrian degradation.

---

## Q3: Explain the 3-Strike NaN Shield for the foundation cycle.

### Purpose
Detect and abort training early if **numerical instability** (gradient explosion or NaN/Inf loss) occurs, preventing multi-day compute waste.

### Implementation (btl_stage1_foundation.py:~220-240)

```python
# GradScaler monitors overflow every backward pass
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    loss = model(batch)
    
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
scaler.step(optimizer)
scaler.update()

# Check for overflow (per-GPU buffers, 1 per A5500)
_found_inf_per_device = scaler._found_inf_per_device
overflow_count = sum(
    v.item() for v in _found_inf_per_device.values()
    if isinstance(v, torch.Tensor) and v.item() > 0
)
```

### Strike Counter Logic

```python
nan_strike_count = 0
MAX_STRIKES = 3

# Every epoch, after training step:
if overflow_count > 0:
    nan_strike_count += 1
    log.warn(f"[NaN WATCHDOG] Strike {nan_strike_count}/3 — overflow detected")
    
    # Log GradScaler state
    log.info(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
    log.info(f"  Loss scale: {scaler.get_scale():.0f}")
    log.info(f"  Overflow count: {overflow_count}")
else:
    nan_strike_count = 0  # Reset on successful epoch

if nan_strike_count >= MAX_STRIKES:
    log.error("[NaN WATCHDOG] ABORT — 3 strikes reached")
    # Save emergency checkpoint
    torch.save(model.state_dict(), "emergency_ckpt_epoch_N.pt")
    sys.exit(1)
```

### What Triggers Strikes

**Strike 1:** First overflow (usually in epoch 3–5)
- Loss scale is halved automatically by GradScaler
- Log warning with LR, loss scale, overflow count

**Strike 2:** Second overflow (within ~5 epochs)
- Indicates LR too high or bad data normalization
- Log concern; suggest reducing LR in protocol.yaml

**Strike 3:** Third overflow (triggers abort)
- Training is unstable; abort to prevent NaN propagation
- Prompt user to:
  1. Check data integrity (`python preflight_diagnostic.py`)
  2. Reduce LR (e.g., `lr: 0.001` instead of `0.01`)
  3. Restart with `--resume` flag (optional checkpointing)

### Example Abort Log

```
[14:32:15] [INFO] Epoch 01/100 loss=29.5432
[14:33:20] [INFO] Epoch 02/100 loss=25.1234
[14:34:30] [WARN] [NaN WATCHDOG] Strike 1/3 — overflow detected
[14:34:30] [INFO]   LR: 0.010000, Loss scale: 65536, Overflow count: 1
[14:35:45] [INFO] Epoch 03/100 loss=22.8756
[14:36:55] [WARN] [NaN WATCHDOG] Strike 2/3 — overflow detected
[14:36:55] [INFO]   LR: 0.010000, Loss scale: 32768, Overflow count: 2
[14:37:10] [ERROR] [NaN WATCHDOG] ABORT — 3 strikes reached
[14:37:10] [INFO] Emergency checkpoint saved: emergency_ckpt_epoch_03.pt
```

### Safety Properties

**Why 3 strikes (not 1)?**
- **False positive avoidance:** A single overflow during a batch with difficult samples is recoverable
- **LR adaptation:** GradScaler automatically halves loss scale on overflow; 2 overflows give it a chance to recover
- **Threshold:** 3 successive overflows = high confidence of true instability

**Recovery Path (manual)**
```bash
# Reduce LR in protocol.yaml
training:
  lr: 0.001    # Down from 0.01

# Restart (checkpoint recovery via --resume flag if implemented)
python btl_stage1_foundation.py \
  --arch yolov8 --level L1 --epochs 100 --lr 0.001
```

**UI Integration (hpc_ui/app_v2_forensic.py)**
```python
# Forensic Log Console will display:
# [NaN WATCHDOG] Strike 1/3 — overflow detected
# [NaN WATCHDOG] Strike 2/3 — overflow detected
# [NaN WATCHDOG] ABORT — 3 strikes reached

# Prompts user to open Emergency Checkpoint Recovery dialog
# (not auto-implemented; manual intervention required)
```

### Related Protections

**Also in pipeline:**
- **Pixel NaN shield** (before AMP): `np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)`
- **Loss validation:** Assert loss is finite before backward
- **Gradient clipping:** (Optional in protocol; not currently active)

---

## Summary Table

| Question | Answer |
|----------|--------|
| **DSI Role** | Bridges domain gap (Phase 2) by learning style token S* from RealDriveSim; enables L4 generative cohort (7,539 auto-annotated images) |
| **Golden Trio** | Car (COCO 1), Pedestrian (COCO 2), Truck (COCO 3); enforced across models/data/metrics |
| **NaN Shield** | 3-strike counter on GradScaler overflow; abort if 3 overflows in ~5 epochs to prevent compute waste |

---

**End of Q&A**
