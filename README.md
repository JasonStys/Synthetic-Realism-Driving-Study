<div align="center">

# Synthetic Realism Study

### How Realistic Does Synthetic Data Need to Be?
### Quantifying Performance and the Optimal Synthetic-Real Data Balance for Autonomous Vehicle Perception

Evan Petersen, Malcolm Zartman, Jaiden Camp, Jason Stys, Carson Cooley, Kian Khederzadeh

<img src="phase0_data_prep/figures/pipelineDiagram.png" width="620"/>

</div>

## Overview

This project investigates the relationship between **synthetic data realism** and **real-world 2D object detection performance**. Rather than designing new models or simulation systems, it asks a practical question:

> At what level of visual realism does synthetic training data stop providing meaningful gains, and how much real data is needed to compensate for the gap?

Domain gap is quantified using **Frechet Inception Distance (FID)**, computed between each synthetic dataset and all four real-world datasets. Detection performance is then measured across all combinations of synthetic training set, model architecture, and real test set, totaling **27 evaluations**.

### Bridged Transfer (BTL) ablation — active protocol

A **rigorous ablative track** (Li et al. 2024; Silva et al. 2025) is documented in **`phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`**. It standardizes:

- **Volume:** **7,539** images per synthetic level (UrbanSyn cap); **Synscapes** and **RealDriveSim** are **randomly subsampled** to match — no level exceeds this count.
- **Scale:** Median bbox area aligned to **~3,632 px²** (RealDriveSim baseline) to limit scale confounds.
- **Classes:** Unified **3-class** detection — **Car**, **Pedestrian**, **Truck** (see `phase1_model_training/src/class_mapping.py`).
- **Levels:** L1 Synscapes (clear day), L2 UrbanSyn (fog/haze + dual lighting), L3 RealDriveSim (adverse + LiDAR–camera fusion analysis).
- **Training:** **Bridged Transfer++** — full synthetic pretrain, **FC reinit** before real fine-tuning, real data in **10%** increments (KITTI / Cityscapes).

Configs and utilities live under **`phase1_model_training/`** (YAML levels, Drago/Reinhard vs linear/Lee postprocess stubs, logging templates). **Sampling script:** `phase0_data_prep/scripts/sample_unified_volume.py`.

The study is constrained to:
- RGB-only 2D object detection (no 3D, no segmentation, no tracking)
- Existing synthetic datasets (no new data generation)
- Controlled, reproducible experiments evaluated on real-world driving data

## Datasets

### Synthetic Training Sets

Primary **FID benchmark** trio (Phase 0 / historical matrix): low / medium / high realism:

| Dataset | Realism | Description |
|---|---|---|
| **PreSIL** | Low | GTA V game engine footage with 2D bounding box annotations |
| **Synscapes** | Medium | Photorealistic synthetic urban driving scenes |
| **RealDriveSim** | High | Simulation-based urban driving, closest FID to real-world imagery |

**BTL ablation (Phase 1):** uses **UrbanSyn** as the volume reference (**7,539** images). **Synscapes** and **RealDriveSim** are **subsampled** to that cap; labels are mapped to a unified **3-class** taxonomy (**Car / Pedestrian / Truck**). See **`phase1_model_training/docs/BTL_EXPERIMENT_PLAN.md`**.

The original FID study used **20,000** images per synthetic set with fairness equalization; the BTL track **does not** use that volume — it enforces the **7539** cap instead.

### Real-World Datasets

| Dataset | FID Computation | 2D Detection Evaluation |
|---|---|---|
| **BDD100K** | Yes | Yes |
| **Cityscapes** | Yes | Yes |
| **COCO 2017** | Yes | Yes |
| **KITTI** | Yes | No (3D annotations only) |

FID is computed against all four datasets to produce a complete domain gap picture. Model training and evaluation uses only the three 2D-annotated test sets: BDD100K, Cityscapes, and COCO 2017.

## Detection Models

| Model | Paradigm |
|---|---|
| **YOLOv8** | One-stage detector |
| **Faster R-CNN** | Two-stage detector |
| **DINO** | Transformer-based detector |

**BTL branch:** CNN experiments use **YOLOv10-class** detectors (linear exposure + Lee color transfer); Transformer experiments use **DINO / SegFormer** (Drago + Reinhard with SSIM target selection). See `phase1_model_training/configs/protocol_constants.yaml`.

All models are trained under protocol-defined conditions (epochs, augmentations, **Bridged Transfer++** where applicable).

## Experimental Structure

Every synthetic training set is paired with every model and evaluated on every real test set:

```
3 synthetic datasets x 3 models x 3 real test sets = 27 evaluations
```

| Train | Model | Test |
|---|---|---|
| PreSIL | YOLOv8 | BDD100K |
| PreSIL | YOLOv8 | Cityscapes |
| PreSIL | YOLOv8 | COCO 2017 |
| PreSIL | Faster R-CNN | BDD100K |
| ... | ... | ... |
| RealDriveSim | DINO | COCO 2017 |

## Research Phases

### Phase 0 - Dataset Preparation and Domain Gap Analysis (Complete)

**Goal:** Measure how visually different each synthetic dataset is from real-world imagery.

FID is computed between each of the 3 synthetic datasets and each of the 4 real-world datasets, producing a **3x4 domain gap matrix**. Features are extracted using a pretrained InceptionV3 network (2048-dim embeddings). FID is computed from the mean and covariance of those embeddings using the standard `pytorch-fid` implementation.

**Output:** A full FID matrix ranking synthetic datasets by domain gap, used as the continuous realism variable in Phase 1 and Phase 2.

```
phase0_data_prep/
+-- preprocessing/    download and extraction scripts for all datasets
+-- scripts/          label generation, sampling, HuggingFace upload
+-- notebooks/        FID computation, fairness diagnostics, dataset visualization
+-- figures/          all generated plots and tables
+-- results/          FID scores and intermediate outputs
```

### Phase 1 - Cross-Domain Detection Benchmarking (Upcoming)

**Goal:** Determine how FID score predicts real-world 2D detection performance, and (BTL track) measure **critical realism**, **transfer ROI**, and **fusion recovery**.

Each model is trained on each synthetic dataset then evaluated on all three real test sets, producing 27 evaluations for the classic matrix. The **BTL** track adds: **FC reinit**, **10% real increments**, **class-specific mAP deltas**, **Canny/Chamfer edge metrics**, and **LiDAR fusion gain** (L3).

Key analyses:
- mAP vs. FID score per model and test set
- Realism-performance curve across model architectures
- Diminishing returns threshold where more realism stops helping
- **BTL:** synthetic saturation epoch, bridge effectiveness, adverse fusion recovery

```
phase1_model_training/
+-- docs/             BTL_EXPERIMENT_PLAN.md (protocol SSOT)
+-- configs/          protocol_constants.yaml, levels L1–L3
+-- scripts/          verify_btl_data.py, export_urbansyn_yolo.py
+-- src/              class_mapping, postprocess, logging_metrics, bbox_stats
+-- train/            pilot_yolo.py (+ future DINO/MMDet entrypoints)
+-- results/          per-experiment evaluation outputs
```

**Pilot workflow:** see **`phase1_model_training/README.md`** (verify → YOLO export → `pilot_yolo.py`).

### Phase 2 - Synthetic-Real Data Proportionality Analysis (Upcoming)

**Goal:** Determine how much real data is needed to compensate for a given domain gap.

Best-performing Phase 1 models are retrained using controlled synthetic-real mixtures at 10% increments:

| Synthetic | Real |
|---|---|
| 100% | 0% |
| 90% | 10% |
| 80% | 20% |
| 70% | 30% |
| 60% | 40% |
| 50% | 50% |
| 40% | 60% |
| 30% | 70% |
| 20% | 80% |
| 10% | 90% |
| 0% | 100% |

```
phase2_synthetic_splits/
+-- mixing/           scripts for constructing synthetic-real split datasets
+-- results/          mAP gain curves and mix ratio analysis
```

## Evaluation Metrics

| Category | Metrics |
|---|---|
| Detection performance | mAP, precision, recall, mAP at IoU thresholds, mAP by object size |
| Efficiency | Inference speed (FPS), training time, compute cost |
| Domain gap | FID (pytorch-fid standard implementation) |

## Repository Layout

```
Synthetic_Realism_Study/
+-- phase0_data_prep/         Dataset preparation and domain gap analysis (complete)
+-- phase1_model_training/    BTL protocol, configs, and training utilities (in progress)
+-- phase2_synthetic_splits/  Synthetic-real data proportionality analysis (upcoming)
+-- requirements-phase1.txt   Postprocess / export scripts
+-- requirements-train.txt    torch + ultralytics for YOLO training
+-- Datasets/                 Local datasets, gitignored
+-- .env                      API credentials, never committed
+-- .gitignore
```
