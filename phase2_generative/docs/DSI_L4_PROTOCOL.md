# Dataset Style Inversion (DSI) + Level 4 Generative Cohort
## BTL++ Phase 2 — Style-Generative Audit Protocol

**Status:** Design-complete — awaiting dependency install (`diffusers`, `transformers`, `nltk`) and cluster-accessible SD v1.5 weights.  
**SSOT for Phase 1 constants:** `phase1_model_training/configs/protocol.yaml` · Stage 1–2 execution narrative: `docs/STAGE2_PLAN.md`, `docs/REPRO_STAGE1.md`.  
**This document adds:** DSI style token, L4 cohort, Efficiency Bridge comparison (Variants A–E).

---

## 1. Motivation

The existing BTL++ hierarchy (L1→L3) narrows the domain gap via progressively realistic
3D-engine rendering:

| Level | Cohort | Key Feature | Known Gap |
|-------|--------|-------------|-----------|
| L1 | Synscapes | PBR materials, global illum. | Flat weather, no sensor noise |
| L2 | UrbanSyn | Fog/haze + Drago TMO | No adverse weather |
| L3 | RealDriveSim | Adverse weather + LiDAR fusion | Silent Bus gap; style mismatch to Cityscapes |

**Hypothesis:** A style-aligned generative cohort (L4) trained with DSI-optimised tokens
will close the residual appearance gap faster (per mAP/image) than the LiDAR-fusion
increment alone, providing a superior Informational ROI for the final real-data bridge.

---

## 2. Dataset Style Inversion (DSI)

### 2.1 Objective

Learn a single continuous style token **S*** that encodes the *appearance distribution*
of the target domain (RealDriveSim L3 + Cityscapes) inside the Stable Diffusion v1.5
text-embedding space.

### 2.2 Optimisation Equation

```
S* = argmin_S  E_{x~D_target, t~U[1,T], ε~N(0,I)}  ||ε - ε_θ(z_t, t, C_i(y_S))||²₂
```

Where:
- `x`        — target-domain image (sampled from L3 or Cityscapes val split)
- `z_t`      — noisy latent: `z_t = √ᾱ_t · E(x) + √(1−ᾱ_t)·ε`  (`E` = VAE encoder)
- `ε`        — ground-truth noise realisation ~ N(0,I)
- `ε_θ`      — frozen SD v1.5 U-Net noise predictor
- `C_i(y_S)` — CLIP text encoder applied to prompt `y_S = [prefix | S | class_token]`
- `S`        — learnable embedding vector (dim=768, one per token slot)

Only **S** receives gradients; all other model parameters are frozen.

### 2.3 Target Domain Images

| Source | Split used | N images |
|--------|-----------|---------|
| RealDriveSim adverse_weather_batch_1 | random 1 000 frames | 1 000 |
| Cityscapes val | full val set | 500 |

Images are resized to 512×512 before VAE encoding.

### 2.4 Training Schedule

| Param | Value | Rationale |
|-------|-------|-----------|
| Steps | 3 000 | Empirically sufficient for single-token TI (Gal et al. 2022) |
| Optimiser | AdamW, lr=5e-4 | Standard for textual inversion |
| Scheduler | Cosine decay to 1e-5 | Prevents late-stage oscillation |
| Batch size | 4 | Fits RTX A5500 24 GB at 512² |
| Timestep sampling | Uniform [1, 1000] | Full noise schedule coverage |
| Token initialisation | "photograph" embedding | Nearest semantic initialisation |
| Checkpoint interval | 500 steps | Save S_500…S_3000 for ablation |

### 2.5 Output Artefact

`phase2_generative/outputs/dsi_token/S_star.pt`  
— a `torch.Tensor` of shape `[1, 768]`, the optimised style embedding.

---

## 3. Level 4 — Generative Cohort

### 3.1 Generation Model

**Stable Diffusion v1.5** (`runwayml/stable-diffusion-v1-5`)

Chosen over SDXL because:
- Smaller VRAM footprint (fits alongside YOLO training on second A5500)
- SD v1.5 fine-tunes from textual inversion are the most widely validated
- SDXL prompt-adherence at guidance_scale=2.0 is less predictable

### 3.2 Prompt Engineering — WordNet Hypernym Augmentation

To resolve polysemy (e.g., "car" = automobile OR playing card) and maximise semantic
precision, each class prompt is built as:

```
"[S*] {class_name}, {hypernym}, {wordnet_definition}, in a {places_scene}"
```

| BTL Class | class_name | hypernym h_c | definition d_c (truncated) |
|-----------|-----------|-------------|---------------------------|
| car | automobile | motor vehicle, self-propelled wheeled conveyance | "a motor vehicle with four wheels, used for transporting passengers" |
| pedestrian | walker | person, traveler, bipedal human | "a person traveling on foot along a road or urban area" |
| truck | motortruck | large motor vehicle, goods vehicle, heavy transport | "a large motor vehicle designed to transport heavy cargo" |

Full WordNet definitions are injected at generation time by `l4_generate_cohort.py`.

### 3.3 Background Diversity — Places365 Template

Prompt template:
```
"[S*] {class_name}, {hypernym}, {wordnet_def}, inside a {places_category}"
```

Places365 scene categories sampled uniformly from the **urban driving** supercategory:
`street, road, highway, parking_lot, crosswalk, bridge, tunnel_outdoor, downtown`

This implements the **"class inside background"** paradigm to decouple foreground
appearance from background appearance, maximising covariate diversity.

### 3.4 Generation Hyperparameters

| Param | Value | Rationale |
|-------|-------|-----------|
| guidance_scale | **2.0** | Low CFG → high diversity, avoids mode collapse |
| num_inference_steps | 50 | DDIM, standard quality |
| image resolution | 768×768 | Downsampled to 1024×768 post-gen |
| images per class | 2 513 | → 7 539 total (matches BTL volume protocol) |
| seed strategy | Sequential 0…2512 per class | Fully reproducible |
| negative prompt | "blurry, cartoon, painting, sketch, watermark" | Exclude non-photo styles |

### 3.5 Annotation Strategy

Ground-truth boxes for L4 images are generated via:
1. **Grounding DINO** (zero-shot, threshold=0.3) applied to each generated image
2. Filtered by class-name match to BTL vocabulary
3. Area-filtered to median 3 632 px² ±10% (BTL protocol)
4. Saved as standard COCO JSON: `Datasets/cache/btl/phase0_final/generative_l4/train_coco.json`

---

## 4. Efficiency Bridge Validation

### 4.1 Comparison Matrix

After Stage 1 (100-epoch synthetic pretraining), evaluate four foundation variants
at each real-data increment (0%, 10%, …, 100%) during Stage 2:

| Variant | Foundation | Extra modality |
|---------|-----------|----------------|
| **A** | L3 only (RGB) | None |
| **B** | L3 + LiDAR fusion | LiDAR verified boxes |
| **C** | L3 + DSI alignment | Style token S* applied at inference |
| **D** | L4 Generative | SD v1.5 + S* + WordNet |
| **E** | L3 + L4 joint | Combined 15 078 images |

### 4.2 Efficiency Bridge Metric

```
InformationalROI(V, r) = ΔmAP(V, r) / ΔImages(r)
```

Where:
- `V` = variant (A–E)
- `r` = real-data increment fraction (0.0…1.0)
- `ΔmAP(V, r)` = mAP50 at increment r minus mAP50 at r=0
- `ΔImages(r)` = number of real images added

The **Critical Realism Threshold** is the smallest `r` where:
```
InformationalROI(V, r) < efficiency_bridge_gain_threshold  (1% mAP per 100 images)
```

### 4.3 Hypothesis to Falsify

> H₀: DSI style-alignment (variants C/D) provides no higher mAP recovery per
> real-data image than L3 LiDAR fusion (variant B) at any increment r ∈ [0.1, 0.5].

Rejection criterion: variant C or D achieves InformationalROI > variant B at ≥3
consecutive increments at p < 0.05 (Wilcoxon signed-rank across 4 architectures).

### 4.4 Reference Baselines from protocol.yaml

| Quantity | Value |
|---------|-------|
| L3 RGB-only mAP50 (r=0) | 44.3% |
| L3 LiDAR-fusion target | 62.9% |
| Bridge gain threshold | 1.0% mAP per 100 imgs |

---

## 5. Integration into BTL++ Experiment Plan

New experiment slots added to the 396-config plan:

| Config block | N configs | Description |
|-------------|---------|-------------|
| L4-only foundation | 4 × 11 = 44 | All 4 archs × 11 real increments |
| L3+DSI (C) | 4 × 11 = 44 | S* applied at inference, no L4 data |
| L3+L4 joint (E) | 4 × 11 = 44 | Combined cohort |
| DSI ablation (token steps) | 4 × 6 = 24 | Steps 500/1000/1500/2000/2500/3000 |

**Total configs with L4/DSI:** 396 + 156 = **552 planned adaptation configs**

---

## 6. Dependencies

Install before running any script in this module:

```bash
pip install diffusers==0.30.3 transformers==4.40.0 accelerate==0.29.3
pip install nltk
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```
Note: diffusers 0.27.2 is incompatible with huggingface_hub>=0.36 (removed `cached_download`).
Pin to 0.30.3 which resolves cleanly against the full dependency graph.

SD v1.5 weights: `runwayml/stable-diffusion-v1-5` (auto-downloaded via HF Hub)  
Places365 categories: bundled in `phase2_generative/configs/places365_urban.txt`

---

## 7. File Map

```
phase2_generative/
├── configs/
│   ├── dsi_config.yaml          # DSI optimisation hyperparams
│   ├── l4_generation.yaml       # L4 generation hyperparams
│   └── places365_urban.txt      # Urban scene categories from Places365
├── docs/
│   └── DSI_L4_PROTOCOL.md       # This file
├── scripts/
│   ├── dsi_style_token_optimization.py   # S* optimisation loop
│   ├── l4_generate_cohort.py             # SD v1.5 + WordNet generation
│   └── efficiency_bridge_validation.py   # Informational ROI comparison
└── outputs/
    ├── dsi_token/               # S_star.pt checkpoints
    ├── generated_images/        # L4 raw images
    └── bridge_validation/       # mAP comparison CSV + plots
```
