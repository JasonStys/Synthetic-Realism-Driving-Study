# Bridged Transfer Learning (BTL) — Critical Realism Threshold Study

**Status:** Active protocol (replaces the older “3×20k PreSIL/Synscapes/RealDriveSim” volume assumption for this ablation).  
**References:** Li et al. 2024; Silva et al. 2025 (methodological grounding in project configs).

This document is the **single source of truth** for the ablative study on **informational richness**, **bridged transfer**, and the **critical realism threshold** for AV perception.

---

## 1. Scientific controls (strict standardization)

| Control | Rule |
|--------|------|
| **Dataset volume** | Randomly sample **Synscapes** and **RealDriveSim** to match **UrbanSyn’s image count** (**7,539**). No level may exceed this count. |
| **Scale alignment** | Verify **median bounding-box area (px²)** across sets aligns with **RealDriveSim baseline ≈ 3,632 px²** to mitigate the “scale gap” seen in older sets (e.g. PreSIL). |
| **Class system** | Unified **3 classes:** **Car** (robust), **Pedestrian** (challenging), **Truck** (diversity anchor). All dataset-specific labels map into these IDs (see `src/class_mapping.py`). |

**Sampling script:** `phase0_data_prep/scripts/sample_unified_volume.py`

---

## 2. Three-level “hierarchy of value” matrix

| Level | Dataset | Focus | Technical configuration |
|-------|---------|--------|-------------------------|
| **L1** | Synscapes | Visual fidelity | **Clear day** only; native high-res textures, standard PBR. |
| **L2** | UrbanSyn* | Functional realism | Participating media (fog/haze); dual lighting (HDRI + key directional). |
| **L3** | RealDriveSim | Safety robustness | **Adverse splits** (rain, night, heavy fog); **LiDAR–camera fusion** for recovery analysis. |

\*UrbanSyn defines the **volume cap** (7,539 images).

Configs: `configs/levels/L1_synscapes.yaml`, `L2_urbansyn.yaml`, `L3_realdrivesim.yaml`.

---

## 3. Architectural “secret sauces” (post-processing by backbone)

| Branch | Tonemapping | Color transfer |
|--------|-------------|----------------|
| **Transformer** (DINO / SegFormer) | **Drago** TMO (`cv2.createTonemapDrago`) — mitigates clamped highlights | **Reinhard** with **SSIM-based** target selection |
| **CNN** (YOLOv10 family) | Linear exposure + posterior clamp | **Lee** color transfer with random target selection |

Implementation entry points: `phase1_model_training/src/postprocess_pipeline.py`

---

## 4. Training protocol: Bridged Transfer++

1. **Synthetic pre-training:** **100 epochs** on **100%** synthetic data; **no layer freezing**. **Mixup** enabled.
2. **The bridge:** **Discard and re-init the final classifier (FC)** before real-data fine-tuning to strip synthetic shortcuts.
3. **Real fine-tuning:** KITTI / Cityscapes in **10% real increments** (transferability ROI curve).

Constants and run templates: `configs/protocol_constants.yaml`, `src/logging_metrics.py`.

---

## 5. Logging & debugging (mandatory)

For **every** run, log at minimum:

| Requirement | Purpose |
|-------------|---------|
| **Class-specific mAP delta** | `mAP_Car − mAP_Ped` on synth and real probes — **class-dependent threshold** |
| **Edge-aware integrity** | Canny masks → **Chamfer distance** at object boundaries (“flying pixels” / blur) |
| **Fusion recovery (L3)** | mAP gain from **LiDAR fusion vs RGB-only** under adverse weather (track target recovery) |
| **Synthetic saturation epoch** | First epoch where synth val improvement stalls (reference ~10k-image saturation for ResNet-class backbones) |

**FC reinit failure alerts** are defined in `src/logging_metrics.py` (e.g. real probe not improving, feature distance not shrinking).

---

## 6. Negative transfer (Silva et al. 2025–style mixing)

If **noisy Monte Carlo** and **denoised** renders are mixed without explicit conditioning:

- Stratify validation by **render regime**; watch **bimodal** edge Chamfer and **regime-specific** mAP.
- Log batch-level **noise / contrast proxies** to catch **photometric inconsistency**.

---

## Repository map

```
phase1_model_training/
  docs/BTL_EXPERIMENT_PLAN.md    ← this file
  configs/protocol_constants.yaml
  configs/levels/L1_synscapes.yaml
  configs/levels/L2_urbansyn.yaml
  configs/levels/L3_realdrivesim.yaml
  scripts/
    verify_btl_data.py           ← UrbanSyn pairing + median bbox area
    export_urbansyn_yolo.py      ← UrbanSyn → YOLO
    export_coco_yolo.py          ← Synscapes / RealDriveSim (COCO) → YOLO
  train/
    pilot_yolo.py                ← Ultralytics 100-epoch pilot (optional)
  src/
    class_mapping.py
    postprocess_pipeline.py
    logging_metrics.py
    bbox_stats.py
  README.md                      ← step-by-step “what to run now”
requirements-phase1.txt
```

## Operational steps (UrbanSyn pilot)

1. `python phase0_data_prep/preprocessing/download_urbansyn.py`
2. `python phase1_model_training/scripts/verify_btl_data.py`
3. `python phase1_model_training/scripts/export_urbansyn_yolo.py --out Datasets/cache/btl/urbansyn_yolo`
4. `pip install ultralytics` then `python phase1_model_training/train/pilot_yolo.py --data .../dataset.yaml`
