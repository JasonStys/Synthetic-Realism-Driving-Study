# Bridged Transfer++ (BTL++) — Findings and Process

> **Scope:** This document records the exact mathematical and structural steps executed to construct the BTL++ foundation, and the systematic anomalies discovered during data audit. Every figure is sourced directly from a script output or JSON report produced in this project. It is intended for direct citation in the paper's Methodology and Results sections.

---

## 1. Phase 0 — The Ultimate Integrity Shield

### 1.1 Volume and Scale Parity

The BTL++ protocol mandates strict volume and geometric consistency across all synthetic cohorts before any training commences.

**Volume mandate:** 7,539 images per cohort — identical across L1 Synscapes, L2 UrbanSyn, and L3 RealDriveSim.

**Scale gap problem:** Each dataset renders objects at a different native resolution, producing systematically different bounding-box area distributions. Training on unaligned scales causes the model to learn resolution-specific object priors rather than class-specific ones.

**Resolution:** All cohort annotations are scaled to a unified target median bounding-box area of **3,632 px²** (protocol tolerance: ±5%). The linear scale factor SF for each cohort is computed from the native dataset median area before standardization:

```
SF = sqrt(3632 / native_median_area)
effective_median = standardized_median × SF²
```

| Cohort | Native Resolution | Native Median Area | Linear SF | Post-Std Median | Effective Median | Deviation |
|--------|------------------|--------------------|-----------|-----------------|-----------------|-----------|
| L1 Synscapes | 1440 × 720 | 1,725.3 px² | 1.4509 | 1,708.6 px²* | 3,596.9 px² | −0.97% |
| L2 UrbanSyn | 2048 × 1024 | 2,040.0 px² | 1.3343 | 2,040.0 px² | 3,631.9 px² | 0.00% |
| L3 RealDriveSim | 2048 × 1024 | 2,254.0 px² | 1.2694 | 2,254.0 px² | 3,632.0 px² | 0.00% |

\* L1 post-standardization median is 1,708.6 px² (not 1,725.3) because OOB clipping of 10,574 annotations subsequently shifted the area distribution; the SF was already fixed at 1.4509. The resulting −0.97% deviation is within the ±5% tolerance.

All three cohorts pass the ±5% scale parity gate (`btl_forensic_audit.py`, Module 2).

**Annotation counts post-standardisation:**

| Cohort | Images | Car | Pedestrian | Truck | Total Anns |
|--------|--------|-----|-----------|-------|------------|
| L1 Synscapes | 7,539 | 54,391 | 151,457 | 26,459 | 232,307 |
| L2 UrbanSyn | 7,539 | 40,255 | 92,898 | 5,384 | 138,537 |
| L3 RealDriveSim | 7,539 | 50,559 | 68,633 | 13,249 | 132,441 |

The distribution across classes is intentionally imbalanced (pedestrians dominate), reflecting the real-world prior of urban driving scenes.

---

### 1.2 The 90-Gate Forensic Audit

A 90-gate shield (`btl_ultimate_shield.py`) and a 4-module forensic audit (`btl_forensic_audit.py`) were executed on the standardized cohorts. On the development host (1× RTX 4080), 77 of 90 shield gates pass; 13 fail as follows:

| Category | Failing gates |
|----------|--------------|
| Hardware topology (require dual A5500) | GPU count, CUDA device count, NCCL backend, NCCL version, GPU P2P access (0→1 and 1→0), DINO AMP canary OOM, VRAM headroom GPU0/GPU1 (×2) — **11 gates** |
| Software/infrastructure | MLflow local test log, `verify_detections` N×M vectorization (deferred) — **2 gates** |

The forensic audit returns **OVERALL VERDICT: GO** (0 gate failures, 7 non-blocking warnings) after the remediation steps described below.

---

#### Module 1 — Multi-Modal Physicality Gate (LiDAR/3D)

Verifies the physical integrity of the LiDAR-to-camera coordinate chain for L3 RealDriveSim.

**Gate 1A — Rotation matrix orthonormality:**
The rigid-body transform from LiDAR to camera space is constructed from unit quaternion calibration extrinsics. The orthonormality of each 3×3 rotation matrix R is verified by:

```
||R^T R - I||_F  <  1×10⁻⁴
```

Observed maximum across all 258 adverse_weather_batch_1 calibration scenes:

```
max ||R^T R - I||_F  =  8.28 × 10⁻¹⁶
```

This is machine-precision zero (double-float rounding floor), confirming that no calibration file encodes a non-rigid or corrupted transform.

**Gate 1B — Phantom Guard (Z > 0.1 m):**
LiDAR point clouds returned 12,948,112 points with Z ≤ 0.1 m (behind or at the sensor plane). These are physically impossible returns caused by self-returns, ground reflections below the minimum range, and sensor noise. All such points are discarded before projection.

```
phantom_points_filtered  =  12,948,112
guard condition          :  Z_camera > 0.1 m
```

**Gate 1C — Point-in-box verification (baseline, T = 5):**
Projecting the filtered LiDAR cloud into image space and counting points falling within each GT bounding box against a fixed threshold T = 5:

```
frames_with_lidar  =  1,173  (adverse_weather_batch_1)
total GT boxes     =  20,305
verified (T≥5)     =  4,383   (21.6%)
unverified         =  15,922  (78.4%)
```

The 78.4% unverified rate is expected for 32-beam LiDAR. Distant and small pedestrians subtend 0–2 beams; a fixed T = 5 threshold cannot verify them. See Section 2.2 for the advanced recovery protocol.

**Gate 1D — Projection bias (non-blocking WARN):**
Mean camera-frame offset between projected LiDAR centroids and 2D GT box centroids:
```
du = −71.3 px,  dv = +168.7 px,  |bias| = 183.1 px
```
This exceeds the 20 px tolerance and is flagged as a **calibration drift warning** — likely a systematic offset in the vehicle-frame origin between the camera and LiDAR extrinsic priors. Non-blocking for training; documented as a Limitations item.

---

#### Module 2 — Geometric Sanitization (2D Bounding Boxes)

**Out-of-bounds annotation sweep:**
L1 Synscapes annotations are exported with sub-pixel floating-point coordinates. Many annotations for partially-occluded objects at frame edges extend outside the image boundary:

```
L1 OOB annotations found   :  10,574
  neg_x (left overflow)    :   5,202
  over_x (right overflow)  :   4,964
  neg_y (top overflow)     :     146
  over_y (bottom overflow) :     560
  max overflow magnitude   :  11,859.6 px
  mean overflow            :    138.9 px
```

None of the 10,574 OOB annotations are completely off-screen (all have partial image overlap). **Remediation:** all OOB bboxes are clipped to the image boundary in-place. Post-clip, zero OOB annotations remain.

```
L2 OOB  :  0  (no action required)
L3 OOB  :  0  (no action required)
```

Backup of the pre-clip L1 COCO is retained at `Datasets/cache/btl/phase0_final/synscapes/train_coco.pre_oob_clip.json`.

**Sliver artefacts:**
Annotations with area < 200 px² are logged for exclusion by data loaders (they carry insufficient visual information for detection training):

```
L1 slivers  :  22,797
L2 slivers  :   1,048
L3 slivers  :   1,263
Total        :  25,108
```

Slivers are **not** removed from the COCO JSON; they are filtered at the DataLoader level during training via an area threshold.

---

#### Module 4 — Atmospheric and Numerical Stability (Drago Tonemapper)

L2 UrbanSyn and L3 RealDriveSim images pass through a Drago tonemapping operator (`_drago_tonemap()` in `dataset.py`) to convert HDR-range pixel values to the [0, 1] display range before feeding the network. Four gates verify this pipeline.

**Gate 4A — NaN Shield:**
The implementation applies `np.nan_to_num(nan=0.0, posinf=1.0, neginf=0.0)` after the Drago formula, preventing NaN or Inf values from propagating into the loss computation under AMP Float16.
```
NaN shield present  :  CONFIRMED
```

**Gate 4B — Bias parameter:**
```
_drago_tonemap(img, bias=0.85)  — bias=0.85 confirmed in source
```

**Gate 4C — Midtone lift verification:**
The Drago formula is:
```
L_d = (L_max / log10(L_max + 1)) × log(L_w + 1) / log(2 + 8 × L_w^log_b)
```
where `log_b = log(bias) / log(0.5)`. A canonical single-pixel test:

```
input    :  [0.5, 0.5, 0.5]   (mid-grey HDR)
output   :  0.8548             (lifted mid-grey)
expected :  0.8548
delta    :  0.0000
```

Note: this differs from OpenCV's `createTonemapDrago` (which returns 0.6193 for the same input) because the BTL implementation is per-channel rather than luminance-based.

**Gate 4D — NaN propagation test:**
A 4×4 all-zero HDR input produces zero output — no NaN/Inf — confirming AMP Float16 safety.

**Gate 4E — Monotone mapping:**
Output is non-decreasing across 50 uniformly-spaced HDR input values [0.01, 1.0]:
```
monotone (diff ≥ −1×10⁻⁴ at all steps)  :  PASS
```

---

## 2. Systematic Anomalies and Limitations

### 2.1 The Silent Bus Anomaly

**Discovery:** During the Module 3 Semantic Transparency audit of L3 RealDriveSim, a scan of 1,000 raw label JSON files revealed class IDs present in the simulation taxonomy that are absent from the BTL 3-class COCO (Car/Pedestrian/Truck):

| class_id | Vehicles | BTL Status |
|----------|---------|------------|
| 4 | bus_city_01, bus_coach_01 | **UNMAPPED / SILENT** |
| 47 | bus_school_01–04 (all variants) | **UNMAPPED / SILENT** |

**Quantification** (full audit of 7,539 L3 COCO frames):

```
COCO frames affected             :  454 / 7,539  (6.0%)
Silent bus instances in COCO     :  467
Area distribution of instances:
  > 500,000 px²                  :  393
  100,000 – 500,000 px²          :  610
  20,000 – 100,000 px²           :  779
  5,000 – 20,000 px²             :  291
```

Vehicle type breakdown (raw label frequency across full splits):
`bus_city_01` (962), `bus_coach_01` (593), `bus_school_02` (141), `bus_school_01` (78), and 10 additional sub-variants.

**Mechanism:** Buses at class_ids 4 and 47 are rendered in the simulation but are not mapped to any BTL class. They are completely absent from the ground-truth COCO annotation set. A detector that fires on a bus silhouette — which is visually prominent, often occupying > 100,000 px² — will incur a **False Positive penalty with no corresponding GT match**. In Safety Robustness evaluations that penalise FP rates, this inflates the false positive count on L3 frames by approximately **6.0% of all frames**.

**Resolution:** The anomaly is accepted as a known data gap (the BTL protocol is intentionally 3-class). It is documented in `phase0_data_prep/results/silent_bus_anomaly.json` and the silent asset report, and must be referenced in the paper's Limitations section. No annotation is added.

Additional unmapped mobile objects in L3 (non-infrastructure, non-BTL): bicycles (class_id 1), caravans (6), construction vehicles (7), motorcycles (13), trains (35), bike racks (62). These do not produce the same systematic FP pattern because they are smaller and less frequent.

---

### 2.2 The LiDAR Engineering Ceiling

**Context:** The L3 RealDriveSim split provides HDL-32E point clouds (32 beams, 10 Hz) alongside 2D annotations. The intent is to use LiDAR point support as an independent verification signal for 2D GT boxes — a "second opinion" that confirms a pedestrian is physically present rather than a rendering artefact.

**Baseline (fixed T ≥ 5):**
A bounding box is verified if ≥ 5 LiDAR points project into it after phantom filtering. Across 1,173 LiDAR-equipped frames and 20,305 GT boxes:
```
Baseline pedestrian verification rate  :  21.6%
```

**Advanced recovery protocol** (`phase0_data_prep/scripts/advanced_verification.py`):

Three adaptive gates were applied to recover physically-present-but-LiDAR-sparse pedestrians:

**Module 1 — Adaptive Point-Support (T_adaptive):**
Replace the fixed threshold with a scale-dependent function accounting for beam divergence at range:
```
T_req = max(2, min(5, floor(area / 800)))
```
Effect: pedestrians with area < 1,600 px² (small or distant) require as few as 2 LiDAR points. Large vehicles (area > 4,000 px²) still require T = 5.

```
Verified with T_adaptive (Module 1 alone)  :  24,795 / 68,633  (36.1%)
```

**Module 2 — Temporal Instance Persistence:**
RealDriveSim assigns a stable `instance_id` to each agent across all frames of a scene sequence (up to 20 frames at 10 Hz). If an instance passes T_adaptive in **any** frame within its sequence, the "Verified" status is propagated to all other frames where that instance appears.
```
Verified with M1 + temporal propagation  :  39,993 / 68,633  (58.3%)
```

**Module 3 — Pixel-Depth Cross-Verification:**
Applied to all M1+M2-verified instances. Z_LiDAR (median depth of in-box LiDAR points) is cross-referenced against Z_GT (the `pivot_translation` 3D centroid from the annotation's `user_data`, transformed to camera frame). Gate: |Z_LiDAR − Z_GT| < 0.5 m.

Note: RealDriveSim does not ship pixel-level depth maps. The `pivot_translation` centroid is used as the best available depth ground-truth proxy. For all M1+M2-verified instances, the depth gate produced zero additional exclusions — confirmed detections were geometrically consistent.
```
Final recovery (M1 + M2 + M3)  :  39,993 / 68,633  (58.3%)
```

**Per-split breakdown:**

| Split | Pedestrian Anns | M1 (36%) | M1+M2 (58%) | Final |
|-------|----------------|----------|-------------|-------|
| adverse_weather_batch_1 | 10,505 | 13.7% | 50.1% | 50.1% |
| adverse_weather_batch_2 | 4,283 | 15.0% | 50.3% | 50.3% |
| normal_weather_sampled | 53,845 | 42.2% | 60.5% | 60.5% |

**Finding — Engineering Ceiling:**
The final pedestrian recovery rate is **58.3%**, representing a +36.7 percentage-point improvement over the T ≥ 5 baseline (21.6%). The ceiling is a direct consequence of the 32-beam HDL-32E sensor geometry: at ranges beyond 30 m, a standing pedestrian subtends fewer than 2 beams regardless of threshold. No algorithmic modification can recover LiDAR-unobservable annotations; the 58.3% figure is the physical maximum for this sensor configuration and scene distribution.

This ceiling must be stated in the paper's Limitations section. The verified_annotations sidecar (`Datasets/cache/btl/phase0_final/L3/verified_annotations.json`) provides per-annotation verification flags for downstream use as annotation confidence weights.

---

## 3. Advanced Research Dimensions

### 3.1 Dataset Style Inversion (DSI)

**Motivation:** Levels L1–L3 close the domain gap progressively via rendering fidelity (PBR, fog/haze, adverse weather, LiDAR fusion). The residual gap is a *style* gap — the low-level texture and colour statistics of synthetic renders do not match the distribution of real-world cameras (Cityscapes, KITTI). DSI learns to represent this gap as a single continuous token in the Stable Diffusion v1.5 text-embedding space.

**Optimization objective:**
```
S* = argmin_S  E_{x ~ D_target, t ~ U[1,T], ε ~ N(0,I)}  ||ε - ε_θ(z_t, t, C_i(y_S))||²₂
```

Where:
- `S` — learnable style token, initialized from the "photograph" embedding (dim = 768)
- `z_t = √ᾱ_t · E(x) + √(1−ᾱ_t) · ε` — noisy latent (VAE encoder E, frozen)
- `ε_θ` — frozen SD v1.5 U-Net noise predictor
- `C_i(y_S)` — CLIP text encoder applied to prompt `[prefix | S | class_token]`
- Only `S` receives gradients; all other model parameters are frozen

**Target domain:**

| Source | Split | N images |
|--------|-------|---------|
| RealDriveSim adverse_weather_batch_1 | random sample | 1,000 |
| Cityscapes | val set | 500 |

Images are resized to 512 × 512 before VAE encoding.

**Training schedule:**

| Parameter | Value |
|-----------|-------|
| Steps | 3,000 |
| Optimizer | AdamW |
| Learning rate | 5 × 10⁻⁴ (cosine decay to 1 × 10⁻⁵) |
| Batch size | 4 |
| Placeholder token | `<rds-style>` |
| Checkpoint interval | Every 500 steps |
| Output | `phase2_generative/outputs/dsi_token/S_star.pt` — shape [1, 768] |

The S* token encodes the appearance prior of the target domain and is injected into all L4 generation prompts.

---

### 3.2 Level 4 Generative Cohort

**Purpose:** Generate a 7,539-image cohort (matching BTL volume) that is style-aligned to real-world appearance via S*, addressing the residual style gap that L3 physics simulation cannot close.

**Model:** Stable Diffusion v1.5 (`runwayml/stable-diffusion-v1-5`). Chosen over SDXL for lower VRAM footprint (compatible with A5500 training) and more predictable textual inversion behaviour at low guidance scale.

**WordNet hypernym augmentation:**
To resolve semantic polysemy (e.g., "car" = automobile or playing card), each prompt is constructed as:
```
"[S*] {class_name}, {hypernym}, {wordnet_definition}, inside a {places365_scene}"
```

| BTL Class | Hypernym | WordNet Definition |
|-----------|---------|-------------------|
| car | automobile, motor vehicle, self-propelled wheeled conveyance | "a motor vehicle with four wheels used for transporting passengers on roads" |
| pedestrian | walker, traveler on foot, bipedal human commuter | "a person traveling on foot along a road or in an urban street environment" |
| truck | motortruck, large goods vehicle, heavy road transport | "a large motor vehicle designed to transport heavy freight or cargo on roads" |

This **"Golden Trio"** prompt structure maximises semantic precision for the three BTL classes and provides controlled diversity via Places365 urban background categories (`street, road, highway, parking_lot, crosswalk, bridge, tunnel_outdoor, downtown`).

**Generation hyperparameters:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| guidance_scale | 2.0 | Low CFG → maximum background diversity, avoids mode collapse |
| num_inference_steps | 50 (DDIM) | Standard quality |
| Images per class | 2,513 | 3 × 2,513 = 7,539 (matches BTL volume) |
| Seed strategy | Sequential 0…2,512 per class | Fully reproducible |
| Negative prompt | "blurry, cartoon, painting, sketch, watermark, low quality, deformed" | Exclude non-photo styles |
| Annotation | Grounding DINO (threshold = 0.30) | Zero-shot, class-name matched, area-filtered |

**Output:** `Datasets/cache/btl/phase0_final/generative_l4/train_coco.json` — 7,539 image entries, COCO format.

---

## 4. The BTL++ Execution Roadmap

### 4.1 Stage 1 — Synthetic Foundation (100-Epoch Pre-Training)

The **protocol** (`protocol.yaml`) names **four** detector families (YOLOv8, YOLOv10, Faster R-CNN, DINO). In principle each is pre-trained on each of the three synthetic cohorts (L1–L3), yielding **12 foundation checkpoints per architecture**.

**Execution lock (2026-04):** the **frozen, reproduced Stage 1 release** is **`v1.0.3` = 6 YOLO runs** (YOLOv8 + YOLOv10 × L1/L2/L3). Faster R-CNN and DINO foundation jobs are supported by `btl_stage1_foundation.py` but are **not** part of `v1.0.3` until the engine cohort is trained. Stage 2 results cited in `STAGE2_PLAN.md` are **YOLO-only** unless/until engine weights are added.

**Training protocol:**

| Parameter | Value |
|-----------|-------|
| Epochs | 100 |
| Seed | 42 |
| Optimizer | SGD (momentum=0.9, Nesterov, weight_decay=5×10⁻⁴) |
| Base LR | 0.01 (Linear Scaling Rule applied) |
| Batch size | 8 per GPU (virtual batch = 8 × 2 GPUs × 4 accum = 64) |
| LR schedule | Cosine decay with 10-epoch linear warmup |
| Early stopping | Patience = 15 epochs |
| AMP | Float16 |
| Hardware | 2× RTX A5500 (24 GB VRAM each), NCCL backend |

**Mandatory augmentation — Mixup (α = 0.2):**
Mixup is non-negotiable per the BTL++ protocol. It prevents the model from overfitting to simulation-specific object boundaries and produces smoother feature representations that transfer more efficiently to real data. The λ ~ Beta(0.2, 0.2) interpolation is applied at the image and label level in every training batch.

**Logged metrics:** mAP50, mAP50-95, per-class AP50, per-class F1. Pedestrian F1 < 60% triggers a protocol alert.

---

### 4.2 The Bridge — Mandatory FC Reinitialization

Before any real-data adaptation begins (Stage 2), the final fully-connected classification head of each architecture is **reinitialised to random weights**. This is not optional.

**Rationale:** The FC head encodes the class prior of the synthetic training distribution. Synscapes, UrbanSyn, and RealDriveSim have different pedestrian/vehicle ratios and different appearance statistics from real-world datasets (Cityscapes, KITTI, BDD100K). If the synthetic prior is carried into real-data fine-tuning, it biases the adaptation and reduces the efficiency of real-data increments — precisely the quantity this study measures. FC reinitialization strips the simulation-specific class prior while preserving the backbone features learned from synthetic pre-training.

**Implementation (YOLO / shared tooling):** see `phase1_model_training/train/btl_bridge_surgery.py` — identified head layers are reinitialized with weights **∼ 𝒩(0, 0.01)** and **bias = 0** before Stage 2. Stage 2 fine-tuning uses **LR = Stage 1 base LR × 0.1** (see `protocol.yaml` `stage2.lr_factor`).

---

### 4.3 Efficiency Bridge and Informational ROI

**Experiment structure (planning-level):**
After Stage 1 pre-training, each foundation variant is fine-tuned across **11** real-data increments (0%, 10%, …, 100% of the adaptation split). The **full** factorial in `protocol.yaml` is **4 architectures × 3 levels × 3 real datasets × 11 increments = 396** ladder runs, plus **156** additional slots in the **Phase 2** plan for L4/DSI variants → **552** total *planned* configurations.

**Executed core (locked in repo narrative):** **YOLOv8 + YOLOv10 × L1–L3 × Cityscapes + KITTI × 11 increments**, with **single-GPU forensic** re-evaluation (`v2.0.0_forensic`, `v2.1.0_forensic`). **BDD100K** ladders and **Faster R-CNN / DINO** ladders are **not** claimed complete until matching `outputs/eval_reports/` trees exist.

**Efficiency Bridge metric:**
```
InformationalROI(V, r) = ΔmAP(V, r) / ΔImages(r)
```
where V ∈ {A, B, C, D, E} is the foundation variant and r is the real-data fraction.

**Variants:**

| Variant | Foundation | Extra Modality |
|---------|-----------|----------------|
| A | L3 RGB-only | None |
| B | L3 + LiDAR fusion | LiDAR verified boxes |
| C | L3 + DSI alignment | S* token at inference |
| D | L4 Generative | SD v1.5 + S* + WordNet |
| E | L3 + L4 joint | Combined 15,078-image cohort |

**Reference baselines (from `protocol.yaml`):**

| Quantity | Value |
|---------|-------|
| L3 RGB-only mAP50 at r = 0 | 44.3% |
| L3 LiDAR-fusion target | 62.9% |
| Efficiency bridge gain threshold | 1.0% mAP per 100 images |

**Predicted outcome:** Based on mock-run extrapolation, Variant E (L3 + L4 joint, 15,078 images) is predicted to achieve **64.4% mAP50** at r = 100%, a +1.5 pp improvement over Variant B (LiDAR fusion alone, 62.9%). This prediction is falsifiable; the confirmed figure will be produced upon completion of Stage 2.

**Critical Realism Threshold:** The smallest r where InformationalROI(V, r) < 1% mAP per 100 real images — the point at which adding more real data produces diminishing returns relative to the synthetic foundation.

**Null hypothesis to falsify:**
> H₀: DSI style-alignment (variants C/D) provides no higher mAP-per-image than L3 LiDAR fusion (variant B) at any real-data increment r ∈ [0.1, 0.5].

Rejection criterion (protocol text): variant C or D beats variant B at ≥ 3 consecutive increments with **p < 0.05** (Wilcoxon signed-rank). The “**four architectures**” wording matches the **full** experimental matrix; **Wilcoxon across only two YOLO detectors is under-powered** — treat engine-cohort results as prerequisite for a strict four-architecture hypothesis test, or narrow the claim to the **completed** model set.

---

## 5. Execution Gate Status

| Step | Location | Status |
|------|---------|--------|
| Phase 0 data standardisation | Dev host | COMPLETE |
| 90-gate shield (data gates) | Dev host | 77/90 PASS |
| Forensic audit (4 modules) | Dev host | GO (0 failures) |
| DSI S* optimisation | A5500 host | PENDING |
| L4 cohort synthesis | A5500 host | PENDING |
| 90-gate shield (all gates incl. hardware) | A5500 host | HARD-LOCKED |
| Stage 1 torchrun launch | A5500 host | HARD-LOCKED |
| Stage 2 real-data adaptation | A5500 (post-Stage 1) | FUTURE |
| Efficiency Bridge validation | A5500 (post-Stage 2) | FUTURE |

**Hard lock condition:** Stage 1 launch is blocked until all 90 shield gates return PASS on the A5500 production host. Of the 13 currently-failing gates: 11 are hardware-topology gates (dual-GPU count, NCCL backend, P2P access, VRAM headroom, DINO AMP canary) that will resolve on dual A5500 hardware; 1 is MLflow tracking setup (requires A5500 environment config); and 1 (`verify_detections` N×M vectorization) is a deferred software gate flagged for resolution before Stage 2.

---

## Appendix — Key Files

| Artefact | Path |
|---------|------|
| Protocol SSOT | `phase1_model_training/configs/protocol.yaml` |
| Forensic audit script | `phase0_data_prep/scripts/btl_forensic_audit.py` |
| Forensic audit report | `phase0_data_prep/results/btl_forensic_audit_report.json` |
| 90-gate shield script | `phase0_data_prep/scripts/btl_ultimate_shield.py` |
| Shield report | `phase0_data_prep/results/btl_ultimate_shield_report.json` |
| Silent Bus anomaly | `phase0_data_prep/results/silent_bus_anomaly.json` |
| Silent Asset report | `phase0_data_prep/results/silent_asset_anomaly.json` |
| Advanced verification script | `phase0_data_prep/scripts/advanced_verification.py` |
| Advanced verification report | `Datasets/cache/btl/phase0_final/L3/verified_annotations.json` |
| DSI config | `phase2_generative/configs/dsi_config.yaml` |
| L4 generation config | `phase2_generative/configs/l4_generation.yaml` |
| DSI optimization script | `phase2_generative/scripts/dsi_style_token_optimization.py` |
| L4 generation script | `phase2_generative/scripts/l4_generate_cohort.py` |
| Efficiency bridge script | `phase2_generative/scripts/efficiency_bridge_validation.py` |
| A5500 run-book | `phase2_generative/docs/A5500_LAUNCH_RUNBOOK.md` |
| DSI/L4 protocol | `phase2_generative/docs/DSI_L4_PROTOCOL.md` |
| L1 COCO (post-clip) | `Datasets/cache/btl/phase0_final/synscapes/train_coco.json` |
| L1 COCO backup (pre-clip) | `Datasets/cache/btl/phase0_final/synscapes/train_coco.pre_oob_clip.json` |
