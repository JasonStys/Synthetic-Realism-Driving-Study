# BTL++ Production Launch — A5500 Run-Book
## HARD-LOCKED until all 90 shield gates return OVERALL VERDICT: GO

Operator: run every command from the workspace root.
Environment: 2× RTX A5500 24 GB | NCCL | Ubuntu / WSL2-prod

---

## Pre-flight checklist (dev host — DONE)

| Item | Status |
|------|--------|
| diffusers==0.30.3 | INSTALLED |
| transformers==4.40.0 | INSTALLED |
| accelerate==0.29.3 | INSTALLED |
| nltk wordnet + omw-1.4 | DOWNLOADED |
| Golden Trio WordNet lookups (car/ped/truck) | VERIFIED |
| 90-gate shield code | READY |
| DSI / L4 scripts | READY |
| btl_stage1_foundation.py PRNG + nan_to_num patches | APPLIED |
| Data: 3× 7539-image COCOs | VERIFIED (all 77 data gates PASS) |

Sync workspace to A5500 host before proceeding.

---

## Step 1 — Dependency provisioning (A5500)

```bash
pip install diffusers==0.30.3 transformers==4.40.0 accelerate==0.29.3 nltk
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"

# Verify
python -c "
import diffusers, transformers, accelerate
from nltk.corpus import wordnet as wn
print('diffusers   :', diffusers.__version__)
print('transformers:', transformers.__version__)
print('accelerate  :', accelerate.__version__)
print('car def     :', wn.synset('car.n.01').definition()[:50])
print('ped def     :', wn.synset('pedestrian.n.01').definition()[:50])
print('truck def   :', wn.synset('truck.n.01').definition()[:50])
"
```

Expected output:
```
diffusers   : 0.30.3
transformers: 4.40.0
accelerate  : 0.29.3
car def     : a motor vehicle with four wheels; usually propelled
ped def     : a person who travels by foot
truck def   : an automotive vehicle suitable for hauling
```

---

## Step 2 — DSI Style Token Optimisation  (~3 h on 1× A5500)

Optimises S* = argmin_S  E||ε - ε_θ(z_t, t, C_i(y_S))||²₂
over 3,000 steps on 1,000 L3 frames + 500 Cityscapes val images.

```bash
python phase2_generative/scripts/dsi_style_token_optimization.py \
    --config phase2_generative/configs/dsi_config.yaml

# Resume if interrupted:
# python phase2_generative/scripts/dsi_style_token_optimization.py \
#     --config phase2_generative/configs/dsi_config.yaml \
#     --resume phase2_generative/outputs/dsi_token/S_2500.pt
```

Checkpoints written every 500 steps:
  phase2_generative/outputs/dsi_token/S_500.pt … S_3000.pt → S_star.pt

Completion criterion: `S_star.pt` exists and loss rolling-avg < 0.05.

---

## Step 3 — L4 Generative Cohort Synthesis  (~18 h on 1× A5500)

Generates 7,539 images (2,513 × 3 classes) using SD v1.5 + S* + WordNet prompts.
guidance_scale=2.0  |  Places365 urban backgrounds  |  Grounding DINO annotation.

```bash
# Requires S_star.pt from Step 2
python phase2_generative/scripts/l4_generate_cohort.py \
    --config phase2_generative/configs/l4_generation.yaml \
    --s_star phase2_generative/outputs/dsi_token/S_star.pt
```

Output:
  Datasets/synthetic/GenerativeL4/images/{car,pedestrian,truck}/l4_*.png
  Datasets/cache/btl/phase0_final/generative_l4/train_coco.json

Completion criterion: COCO JSON contains exactly 7,539 image entries.

```bash
python -c "
import json
coco = json.load(open('Datasets/cache/btl/phase0_final/generative_l4/train_coco.json'))
assert len(coco['images']) == 7539, f'Got {len(coco[\"images\"])}'
print(f'L4 COCO: {len(coco[\"images\"])} images, {len(coco[\"annotations\"])} annotations — OK')
"
```

---

## Step 4 — 90-Gate Shield Verification  (must run on A5500)

ALL 90 gates must return PASS. Zero tolerance for FAIL.

```bash
python phase0_data_prep/scripts/btl_ultimate_shield.py
```

Gates that were FAIL on dev (RTX 4080) and MUST be PASS on A5500:

| Gate | Dev result | Required on A5500 |
|------|-----------|-------------------|
| GPU count >= 2 | FAIL (1 GPU) | PASS |
| CUDA device count >= 2 | FAIL | PASS |
| DINO AMP canary OOM | FAIL (16 GB) | PASS (24 GB each) |
| Peak VRAM GPU0 < 95% | FAIL | PASS |
| VRAM safety buffer GPU0/1 | FAIL | PASS |
| NCCL backend available | FAIL | PASS |
| NCCL version >= 2.x | FAIL | PASS |
| GPU 0→1 P2P access | FAIL | PASS |
| GPU 1→0 P2P access | FAIL | PASS |
| MLflow test log | FAIL | PASS |

Expected terminal output:
```
OVERALL VERDICT: GO
All 90 gates passed. Foundation cycle authorised.
```

**If ANY gate returns FAIL: STOP. Do not proceed to Step 5.**

---

## Step 5 — Foundation Cycle Launch  (POST-GATE GO ONLY)

17.6-day compute cycle. Not reversible without checkpoint overhead.
Launch only after Step 4 returns OVERALL VERDICT: GO.

```bash
torchrun --nproc_per_node=2 \
    phase1_model_training/train/btl_stage1_foundation.py \
    --level L1 --arch yolov8
```

Monitor:
```bash
# Loss / mAP tail (checkpoint every 10 epochs)
tail -f phase1_model_training/outputs/runs/yolov8_L1_foundation/train.log

# VRAM on both GPUs
watch -n 10 nvidia-smi

# Resume if interrupted (PRNG state preserved in checkpoint):
torchrun --nproc_per_node=2 \
    phase1_model_training/train/btl_stage1_foundation.py \
    --level L1 --arch yolov8 \
    --resume phase1_model_training/outputs/weights/yolov8_L1_periodic.pt
```

---

## Step 6 — Efficiency Bridge Validation  (after Stage 2)

```bash
python phase2_generative/scripts/efficiency_bridge_validation.py \
    --results_dir phase2_generative/outputs/bridge_validation \
    --plot
```

This compares InformationalROI(V, r) = ΔmAP(V,r) / ΔImages(r) across
variants A (L3-RGB) → E (L3+L4 joint) to locate the Critical Realism Threshold.

---

## Status summary

| Step | Location | Status |
|------|---------|--------|
| 1. Dependency provisioning | Dev host | COMPLETE |
| 2. DSI S* optimisation | **A5500 host** | PENDING |
| 3. L4 cohort synthesis | **A5500 host** | PENDING |
| 4. 90-gate shield | **A5500 host** | PENDING |
| 5. torchrun L1 YOLOv8 | **A5500 host** | HARD-LOCKED |
| 6. Efficiency bridge | A5500 (post-Stage2) | FUTURE |
