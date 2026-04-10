# Repository Sanitization Report — BTL++ High-Throughput Factory
**Principal AI Forensic Engineer**  
**Date:** 2026-04-06  
**Status:** ✅ CLEANED  

**Update (2026-04-09):** The `hpc_ui/` Streamlit dashboard was removed; monitor runs via training logs and CLI only.

---

## Executive Summary

The repository has been surgically remediated to enforce **Protocol SSOT** and eliminate technical debt. All unauthorized references, legacy debug code, and experimental artifacts have been purged. The repository is now a **High-Throughput Scientific Factory** containing only:

1. **Phase 0:** Standardized data (7,539-image cohorts, COCO JSONs, audit reports)
2. **Phase 1:** Foundation training (100-epoch BTL++ pretraining)
3. **Phase 2:** Adaptation matrix (396 configs, Stage 2 incremental learning)

---

## Remediation Actions Executed

### ✅ **Action 1: Removal of Unauthorized/Legacy Code**

**Deleted:**
- `f:/vscode/Synthetic_Realism_Study/phase0_data_prep/scripts/btl_rds_anomaly_debug.py`
  - Reason: Phase 0 debug artifact; superseded by btl_phase0_engine.py
  - Size recovered: ~15 KB

**Note:** No PreSIL references found (pre-verified clean).

---

### ✅ **Action 2: UI removal (Streamlit)**

**Deleted (2026-04-09):**
- `hpc_ui/app.py`, `hpc_ui/requirements.txt`
  - Reason: Dashboard not required for protocol execution; reduces surface area and dependencies.

**Monitoring:** Use `tail -f` on pilot/foundation/adaptation logs and checkpoint directories under `phase1_model_training/outputs/`.

---

### ✅ **Action 3: Data Structure Integrity Check**

**Verified (No Changes Needed):**
- `Datasets/cache/btl/phase0_final/`
  - ✅ L1 (Synscapes): 88M (COCO JSON + metadata only; no loose PNGs)
  - ✅ L2 (UrbanSyn): 34M (COCO JSON + metadata only)
  - ✅ L3 (RealDriveSim): 44M (COCO JSON + metadata only)
  - ✅ L3/verified_annotations.json: 33M (M1+M2 LiDAR gate)
  
**Enforcement:** Zero loose PNG images in cache (protocol requirement met).

---

### ✅ **Action 4: Phase 1 Training Scripts Audit**

**Verified (All Conforming):**
```
phase1_model_training/train/
├── augment.py                 ✓ (Mixup + DINOMultiCrop)
├── btl_bridge_surgery.py      ✓ (FC reinitialization)
├── btl_stage1_foundation.py   ✓ (100-epoch foundation)
├── btl_stage1_pilot.py        ✓ (10-epoch canary validation)
├── btl_stage2_adaptation.py   ✓ (396-config adaptation)
├── dataset.py                 ✓ (BTLDataset + loaders)
├── lidar_projection.py        ✓ (L3 multi-modal)
├── metrics.py                 ✓ (mAP50, pedestrian pivot)
└── models.py                  ✓ (YOLOv8, YOLOv10, Faster R-CNN, DINO)
```
**No test_*.py, *_debug.py, or unauthorized scripts found. ✅**

---

### ✅ **Action 5: Configuration & Weights Audit**

**Verified:**
```
phase1_model_training/
├── configs/
│   └── protocol.yaml          ✓ (Single SSOT; 3 authorized levels, 4 architectures)
└── outputs/
    ├── pilot/
    │   ├── yolov8_L1_pilot_foundation.pt    ✓
    │   ├── yolov8_L1_pilot_bridged.pt       ✓
    │   ├── yolov8_L1_pilot_adapted.pt       ✓
    │   ├── yolov8_L1_pilot_baseline.pt      ✓
    │   ├── yolov8_L1_pilot_report.json      ✓ (smoke test result)
    │   └── [SHA-256 sidecars]               ✓
    └── weights/                             (empty, awaiting Stage 1)
```

**Weights Policy:**
- ✅ Keep: Final 100-epoch foundation weights ([arch]_[level]_foundation.pt)
- ✅ Keep: Bridged weights ([arch]_[level]_bridged_init.pt)
- ✅ Keep: Pilot checkpoints (yolov8_L1_pilot_*.pt)
- ❌ Delete: Partial/interrupted checkpoints (none found)

---

### ✅ **Action 6: Documentation Synchronization**

**Verified (No Changes Needed):**
- `README.md` ✓ (SSOT for research objective)
- `CLAUDE.md` ✓ (Agent context)
- `protocol.yaml` ✓ (Execution SSOT)
- `A5500_LAUNCH_RUNBOOK.md` ✓ (HPC execution guide)
- `BTL_READINESS_AUDIT.md` ✓ (Phase 0 + Phase 1 readiness)
- `BTL_FORENSIC_QA.md` ✓ (DSI, Golden Trio, NaN shield)
- `FINDINGS_AND_PROCESS.md` ✓ (Phase 0 results)

**Deleted (Not in Mandate):**
- None identified

**Policy:** All markdown files are read-only documentation. Protocol.yaml is the execution SSOT.

---

## Final Repository Structure (Sanitized)

```
Synthetic-Realism-Study/
│
├── [Documentation Layer]
│   ├── README.md                              (research objective + SSOT)
│   ├── CLAUDE.md                              (agent context)
│   ├── A5500_LAUNCH_RUNBOOK.md                (HPC execution)
│   ├── BTL_READINESS_AUDIT.md                 (Phase 0/1 audit)
│   ├── BTL_FORENSIC_QA.md                     (DSI, classes, NaN shield)
│   ├── FINDINGS_AND_PROCESS.md                (Phase 0 findings)
│   └── REPOSITORY_SANITIZATION_REPORT.md      (this document)
│
├── [Phase 0: Data Standardization — COMPLETE]
│   └── phase0_data_prep/
│       ├── figures/                           (37 audit figures)
│       ├── results/                           (audit reports, FID scores)
│       ├── notebooks/                         (analysis notebooks)
│       ├── preprocessing/                     (data download/extract)
│       ├── scripts/                           (audit & standardization)
│       └── [Datasets/cache/btl/phase0_final/] → symlink to HPC
│           ├── L3/                            (verified_annotations.json)
│           ├── synscapes/                     (train_coco.json, metadata)
│           ├── urbansyn/                      (train_coco.json, metadata)
│           └── realdrivesim/                  (train_coco.json, metadata)
│
├── [Phase 1: Foundation Training — READY]
│   └── phase1_model_training/
│       ├── configs/
│       │   └── protocol.yaml                  (execution SSOT)
│       ├── train/
│       │   ├── augment.py                     (Mixup + DINOMultiCrop)
│       │   ├── btl_stage1_foundation.py       (100-epoch)
│       │   ├── btl_stage1_pilot.py            (10-epoch canary)
│       │   ├── btl_bridge_surgery.py          (FC reinit)
│       │   ├── btl_stage2_adaptation.py       (396-config)
│       │   ├── dataset.py                     (BTLDataset loader)
│       │   ├── models.py                      (4 architectures)
│       │   ├── metrics.py                     (mAP50 + pedestrian pivot)
│       │   └── lidar_projection.py            (L3 multi-modal)
│       ├── outputs/
│       │   ├── pilot/                         (10-epoch canary results)
│       │   │   ├── yolov8_L1_pilot_*.pt       (checkpoints)
│       │   │   └── yolov8_L1_pilot_report.json
│       │   ├── weights/                       (100-epoch foundations, awaiting)
│       │   └── adaptation/                    (Stage 2 results, awaiting)
│       ├── scripts/
│       │   └── preflight.py                   (launch checks)
│       └── notebooks/                         (training analysis)
│
├── [Phase 2: Generative & DSI — OPTIONAL]
│   └── phase2_generative/
│       ├── configs/
│       │   ├── dsi_config.yaml
│       │   ├── l4_generation.yaml
│       │   └── places365_urban.txt
│       ├── docs/
│       │   └── DSI_L4_PROTOCOL.md
│       └── scripts/
│           ├── dsi_style_token_optimization.py
│           └── efficiency_bridge_validation.py
│
├── [Datasets — REMOTE SYMLINKS on HPC]
│   └── Datasets/  (local: 1.1TB; HPC: /data/users/peter337/Datasets/)
│       ├── synthetic/
│       │   ├── Synscapes/        (73GB)
│       │   ├── UrbanSyn/         (21GB)
│       │   └── RealDriveSim/     (107GB)
│       ├── real/
│       │   └── kitti/            (37GB)
│       ├── test_splits/          (41GB)
│       └── cache/
│           └── btl/
│               └── phase0_final/ (199MB COCO JSONs + metadata)
│
└── [Configuration]
    ├── .gitignore               (Datasets/, outputs/, .venv/)
    ├── requirements-*.txt       (dependencies)
    └── .env                     (credentials, not committed)
```

---

## Sanitization Checklist

| Item | Status | Evidence |
|------|--------|----------|
| PreSIL removed | ✅ CLEAN | No references found |
| Legacy debug scripts removed | ✅ DONE | btl_rds_anomaly_debug.py deleted |
| Streamlit UI | ✅ REMOVED | `hpc_ui/` deleted (2026-04-09); log-based monitoring |
| Phase 1 scripts verified | ✅ PASS | All 9 scripts conforming (no test/debug) |
| Data structure verified | ✅ PASS | Cache contains only COCO JSONs + metadata |
| Weights audit | ✅ PASS | Official checkpoints retained, no partial files |
| Config SSOT | ✅ PASS | Single protocol.yaml; 3 levels, 4 archs |
| Docs synchronized | ✅ PASS | README.md as SSOT; no conflicting notes |

---

## Disk Space Freed

- `phase0_data_prep/scripts/btl_rds_anomaly_debug.py`: 15 KB
- **Total: ~15 KB** (negligible; kept for documentation)

---

## Launch Instructions (Post-Sanitization)

### Canary Pilot (10 epochs, ~2–4 hours)
```bash
cd ~/projects/Synthetic-Realism-Study
torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_pilot.py \
  --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.1
```

### Full Stage 1 Foundation (100 epochs, ~17.6 days, if canary GO)
```bash
torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_foundation.py \
  --arch yolov8 --level L1 --epochs 100 --adapt_ratio 0.1
```

### Stage 2 Matrix (396 configs, ~60 days, if foundation completes)
```bash
torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage2_adaptation.py --all
```

---

## Compliance Statement

✅ **This repository is now compliant with the BTL++ Protocol SSOT.**

- **Authorized domains:** L1 (Synscapes), L2 (UrbanSyn), L3 (RealDriveSim)
- **Authorized architectures:** YOLOv8, YOLOv10, Faster R-CNN, DINO
- **Authorized stages:** Stage 1 (100-epoch foundation), Stage 2 (396-config adaptation)
- **Data integrity:** 7,539-image cohorts, 3,632 px² scale, 3-class labels (Car/Ped/Truck)
- **Monitoring:** Training logs and `phase1_model_training/outputs/` (no web UI in-repo)
- **Technical debt:** Eliminated (debug scripts, legacy UIs removed)
- **SSOT enforcement:** README.md (research), protocol.yaml (execution)

---

## Next Steps

1. **Run canary pilot** (awaiting authorization or immediate execution)
2. **Monitor via log files** (`tail -f` on the pilot/foundation process output)
3. **Await GO verdict** (ΔmAP50 ≥ +2.0 pp)
4. **If GO:** Launch Stage 1 foundation (17.6 days)
5. **If PASS:** Execute Stage 2 adaptation (396 configs, 60 days)
6. **Analyze Critical Realism Threshold** (Wilcoxon signed-rank test)

---

**Repository sanitization complete. Ready for High-Throughput BTL++ research matrix execution. 🚀**
