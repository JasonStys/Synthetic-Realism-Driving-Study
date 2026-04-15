# BTL++ Stage 2 — Adaptation Plan

> **Status:** Planning — Stage 1 v1.0.3 frozen as baseline (2026-04-14).
> Do not begin Stage 2 training until the open decisions in §1 are resolved.

---

## Baseline

| Item | Value |
|------|-------|
| Stage 1 release | `v1.0.3` — 6 YOLO runs (YOLOv8 + YOLOv10 × L1/L2/L3) |
| Frozen artifacts | `phase1_model_training/outputs/releases/v1.0.3/` |
| Audit notebook | `phase1_model_training/notebooks/btl_stage1_foundation_audit.ipynb` |
| Forensic plots | `phase1_model_training/results/plots/v1.0.3/forensic_D*.png` |
| Engine cohort | Faster R-CNN + DINO — **out of scope** (explicitly skipped) |

---

## §1 Open Decisions (must be closed before training)

### 1.1 L3 Bus / Taxonomy Decision

**Problem:** The 3-class taxonomy (Car, Pedestrian, Truck) has no Bus class.
Visually prominent buses in RealDriveSim fire as Car FP at ~42× the L2 rate
(D4: L3 Car FP = 8,463 vs L2 = 199), inflating L3 Car false positives and
suppressing Car F1 (0.581 vs 0.879 at L2). This is the "Silent Bus Anomaly."

**Options — pick one:**

| Option | Effort | Impact on metrics | Recommended for |
|--------|--------|-------------------|-----------------|
| A. Add Bus as 4th class (relabel data) | High | Cleanest; removes bus FP from Car | Full taxonomy revision |
| B. Ignore-region mask on bus pixels in L3 eval | Medium | Removes bus contribution without relabeling | Quick Stage 2 eval fix |
| C. Accept bias, document it, use delta vs baseline | None | Car F1 comparisons are valid only vs v1.0.3 | Speed; acceptable if bus density is stable |

**Decision:** `[ ]` Option A — extend taxonomy (new data pipeline needed)
             `[ ]` Option B — ignore-region eval mask
             `[x]` Option C — accept bias, compare Stage 2 vs v1.0.3 only *(default until revised)*

> Until this is revisited, **L3 Car metrics in Stage 2 are interpreted only as
> delta vs. the v1.0.3 baseline**, not as absolute Car accuracy.

---

### 1.2 Small-Pedestrian Strategy (L1 + L3 Recall Collapse)

**Problem:** Pedestrian recall at < 32² px is 0.02–0.04 (D2). This is a
data-distribution issue in Synscapes and RealDriveSim, not model capacity.

**Options:**

| Option | Description |
|--------|-------------|
| A. Copy-paste / mosaic augmentation targeting small-ped | Oversample small instances at training time |
| B. Multi-scale inference head (FPN extension) | Add a higher-resolution feature map for tiny objects |
| C. Resolution upsampling for small-ped tiles | Crop + upsample small-ped regions before inference |

**Decision:** `[ ]` *(to be filled)*

---

### 1.3 Scope of Stage 2 Adaptation

**What does "Stage 2" mean for this project?** Choose one primary track:

| Track | Description |
|-------|-------------|
| A. Sensor fusion | Fine-tune YOLO foundation with LiDAR point-cloud auxiliary branch; target: raise L3 LiDAR-verified % from 25–40% toward 58.3% ceiling |
| B. Domain adaptation | Fine-tune on a real-world validation split; measure sim-to-real transfer |
| C. Hard-tier targeted | Focused re-training or data augmentation for L1 small-ped and L3 FP suppression |
| D. Combined | A + C together (recommended: most impactful) |

**Decision:** `[ ]` *(to be filled)*

---

## §2 Stage 2 Pass / Fail Gates

These are the success criteria for Stage 2 to be considered "authorized" for downstream use.

| Gate | Condition | Note |
|------|-----------|------|
| G1 | Pedestrian F1 ≥ 0.60 on ≥ 2 tiers | L2 already passes at Stage 1 (0.71/0.74); Stage 2 must hold L2 and add L1 or L3 |
| G2 | L3 mAP50:95 > 0.21 (Stage 1 baseline) | Any improvement over v1.0.3 L3 result |
| G3 | L3 LiDAR-verified % > 40% for both archs | YOLOv8 at 40.4% (marginal); YOLOv10 at 25.2% (significant headroom) |
| G4 | L3 Pedestrian F1 > 0.30 (Stage 1 baseline) | Minimum: do not regress. Target: > 0.45 |
| G5 | L1/L2/L3 Car mAP50:95 does not regress > 5% vs v1.0.3 | Guard against catastrophic forgetting |
| G6 | Smoke test exits 5/5 passed | Same code health check as Stage 1 |

> **L3 Car caveat (§1.1 Option C):** Gate G5 Car comparison uses v1.0.3 as the anchor.
> Absolute L3 Car numbers remain biased by the bus anomaly until §1.1 is resolved.

---

## §3 Versioning

- Stage 2 training artifacts: `BTL_RUN_TAG=v2.0.0` (first Stage 2 run)
- Audit notebook version: `RESEARCH_VERSION = '2.0.0'`
- Git branch: `stage2-adaptation` (branch off `yolo-training-models` at the v1.0.3 forensic commit)
- Plots: `results/plots/v2.0.0/`

---

## §4 Remaining Stage 1 Checklist (pre-Stage 2 blocker)

- [x] Real-world baseline logged to MLflow `Stage1_Real_Baseline` (jobs 109173–109178, 2026-04-14)
- [x] L3 bus/taxonomy decision documented (§1.1 Option C selected as default)
- [x] Stage 2 pass/fail gates defined (§2)
- [x] v1.0.3 frozen release snapshotted on disk

---

## §5 Real-World Baseline Results (0% real-data anchor)

Evaluated on Cityscapes-val (500 images) and KITTI-val-1k (1 000 images, last-1k of
kitti_train.txt split).  All checkpoints zero-shot (no fine-tuning).

| Run | Cityscapes mAP50 | Cityscapes mAP50:95 | KITTI mAP50 | KITTI mAP50:95 |
|-----|-----------------|---------------------|-------------|----------------|
| YOLOv8  L1 | 0.065 | 0.028 | 0.070 | 0.019 |
| YOLOv8  L2 | **0.197** | **0.093** | 0.030 | 0.011 |
| YOLOv8  L3 | 0.024 | 0.012 | 0.008 | 0.003 |
| YOLOv10 L1 | 0.100 | 0.049 | 0.070 | 0.018 |
| YOLOv10 L2 | **0.184** | **0.089** | 0.050 | 0.014 |
| YOLOv10 L3 | 0.004 | 0.003 | 0.002 | 0.001 |

Key observations:
- **L2 (UrbanSyn / Drago TMO)** checkpoints are the best zero-shot transferors — ~0.19–0.20 mAP50 on Cityscapes.
- **L3 (RealDriveSim)** transfers catastrophically poorly — <0.01 mAP50 on KITTI. The adverse-weather + LiDAR physics produce a domain fingerprint that is destructive to real-world generalisation without adaptation.
- **KITTI generalisation is weak across all runs** (max 0.070) — L1/L2 are street-scene-focused but KITTI has a very different sensor profile (front-facing, low-altitude, motorway). Pedestrian recall on KITTI is near-zero for all runs.
- **All 12 runs fail the pedestrian pivot gate** (F1 < 0.60) on real data — confirming that Stage 2 adaptation is mandatory before deployment.
- Sim-to-real mAP gap (synthetic L2 → real Cityscapes): **0.48 synthetic → 0.197 real** = **−59% relative drop**.  This is the efficiency-bridge anchor.

MLflow experiment: `Stage1_Real_Baseline`
Eval report JSONs: `phase1_model_training/outputs/eval_reports/*_real_*_summary.json`
