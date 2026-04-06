# A5500 Canary Pilot Launch Runbook

**Purpose**: Validate BTL++ foundation training ROI before committing to the full 17.6-day Stage 1 cycle.

**Timeline**: ~2–4 hours (10 epochs, single GPU, 10% KITTI subset)

**Success Criterion**: ΔmAP50 ≥ +2.0pp (BTL-adapted vs real-only baseline)

---

## Pre-Flight Checklist

Before launching, verify:

```bash
# 1. Data in place
ls /data/users/peter337/Datasets/synthetic/Synscapes/ | head -3
# Should show: Synscapes/  (directory)

ls /data/users/peter337/Datasets/real/kitti/training/image_2/ | head -3
# Should show: *.png files (7,481 images)

# 2. Repo up to date
cd ~/projects/Synthetic_Realism_Study  # (adjust path as needed)
git status
# Should be: "On branch main, nothing to commit, working tree clean"

# 3. Python environment
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPUs: {torch.cuda.device_count()}')"
# Should show: CUDA available: True, GPUs: 1 (or 2)

# 4. Pull latest code
git pull origin main
# Should show: "Already up to date" or pull new commits
```

**If any check fails**, see [Troubleshooting](#troubleshooting) below.

---

## Launch Sequence

### Step 1: Set Working Directory

```bash
cd ~/projects/Synthetic_Realism_Study
```

Verify you're in the repo root:
```bash
ls phase1_model_training/train/btl_stage1_pilot.py
# Should output: phase1_model_training/train/btl_stage1_pilot.py
```

### Step 2: Fix Data Permissions

```bash
chmod -R 755 /data/users/peter337/Datasets/
```

This ensures all users can read the dataset files.

### Step 3: Launch the Pilot

#### **For Single GPU (1× A5500):**

```bash
torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_pilot.py \
  --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.1
```

#### **For Dual GPU (2× A5500, if available):**

```bash
torchrun --nproc_per_node=2 phase1_model_training/train/btl_stage1_pilot.py \
  --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.1
```

#### **For Background Execution (recommended):**

```bash
nohup torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_pilot.py \
  --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.1 \
  > pilot_L1.log 2>&1 &

# Monitor progress
tail -f pilot_L1.log
```

---

## What to Expect

### Phase A: Synthetic Foundation (L1, 10 epochs)
**Duration**: ~50–80 minutes

**Expected output**:
```
[INFO] --- Phase A: Synthetic Foundation (L1, 10 epochs) ---
[BTL Loader] PASS  level=L1  split=train  n=6032  pool=7539/7539
[BTL Loader] PASS  level=L1  split=val    n=1507  pool=7539/7539
[SYN Epoch 01/10]  loss=29.5432
[SYN Epoch 02/10]  loss=25.1203
...
[SYN Epoch 10/10]  loss=18.3456
Foundation checkpoint: yolov8_L1_pilot_foundation.pt
```

**Green flags**:
- `[BTL Loader] PASS` appears for both train and val
- Loss steadily decreases (e.g., 29→28→27→...→18)
- No "NaN" or "abort" messages

**Red flags**:
- `[BTL Loader] FAIL` — data not found
- Loss stays flat or increases — training not happening
- `[NaN WATCHDOG] ABORT` — numerical instability

### Phase B: FC Reinitialization
**Duration**: < 1 minute

**Expected output**:
```
[INFO] --- Phase B: FC Reinitialization ---
[INFO]   Reinitialized 9 parameter tensors in FC head.
Bridged checkpoint: yolov8_L1_pilot_bridged.pt
```

### Phase C: KITTI Adaptation (10% real, 10 epochs)
**Duration**: ~20–30 minutes

**Expected output**:
```
[INFO] --- Phase C: KITTI Adaptation (10%, 10 epochs) ---
[ADAPT Epoch 01/10]  loss=75000.5821
[ADAPT Epoch 02/10]  loss=52000.1234
...
[ADAPT Epoch 10/10]  loss=18000.9876
```

**Note**: ADAPT loss is much higher than SYN loss because the model just had its head reinitialized (random weights). This is **normal and expected**. The loss will decrease as the head learns from real data.

### Phase D: Real-Only Baseline (10% real, 10 epochs)
**Duration**: ~20–30 minutes

**Expected output**:
```
[INFO] --- Phase D: Real-Only Baseline (10% KITTI, 10 epochs) ---
[BASE Epoch 01/10]  loss=51.2345
[BASE Epoch 02/10]  loss=48.1234
...
[BASE Epoch 10/10]  loss=42.5678
```

### Phase E: ROI Gate Verdict
**Duration**: < 1 minute

**Expected output**:
```
================================================================
[INFO]   CANARY ROI AUDIT -- VERDICT
================================================================
[INFO]   BTL adapted    mAP50: XX.XX%
[INFO]   Real-only baseline : YY.YY%
[INFO]   Delta              : +ZZ.ZZpp
[INFO]   NaN shield (syn)   : 0 events, overflow=0
[INFO]   NaN shield (adapt) : 0 events, overflow=0
[INFO]   VERDICT            : [GO] or [NO-GO]
```

---

## Decision Tree

### ✅ **VERDICT: GO** (ΔmAP50 ≥ +2.0pp)

**Congratulations!** BTL pre-training is effective. Proceed to full Stage 1:

```bash
torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_foundation.py \
  --arch yolov8 --level L1 --epochs 100 --adapt_ratio 0.1
```

Expected duration: **17.6 days** (single GPU)

### ❌ **VERDICT: NO-GO** (ΔmAP50 < +2.0pp)

**Investigation needed**. Common causes:

1. **L1 (Synscapes) inherently weak for transfer** → Try L3 (RealDriveSim) instead:
   ```bash
   torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_pilot.py \
     --arch yolov8 --level L3 --epochs 10 --adapt_ratio 0.1
   ```

2. **KITTI subset too small (10%)** → Increase ratio:
   ```bash
   # Try 20%
   torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_pilot.py \
     --arch yolov8 --level L1 --epochs 10 --adapt_ratio 0.2
   ```

3. **Model architecture mismatch** → Check if YOLOv8 is appropriate for this domain. Consider FasterRCNN or DINO (modify `--arch` flag).

4. **Data corruption** → Re-verify:
   ```bash
   python -c "
   import json
   from pathlib import Path
   coco = json.loads(Path('/data/users/peter337/Datasets/cache/btl/phase0_final/synscapes/train_coco.json').read_bytes())
   print(f'Images: {len(coco[\"images\"])}')
   print(f'Annotations: {len(coco[\"annotations\"])}')
   "
   # Should show: Images: 7539, Annotations: 232307
   ```

---

## Troubleshooting

### **Error: `[BTL Loader] FAIL — cohort directory not found`**

**Cause**: Data not in expected location

**Fix**:
```bash
# Check actual structure
ls -lh /data/users/peter337/Datasets/

# Ensure symlink or path is correct
ls /data/users/peter337/Datasets/synthetic/Synscapes/Synscapes/img/rgb/ | head -1
# Should show image file like: 1.png
```

**If symlink issue**:
```bash
# Verify no circular symlinks
find /data/users/peter337/Datasets/ -maxdepth 3 -type l -exec ls -L {} \;
```

---

### **Error: `[NaN WATCHDOG] ABORT — consecutive NaN events`**

**Cause**: Gradient explosion during training (learning rate too high, bad data normalization)

**Fix**:

1. **Check data range**:
   ```bash
   python -c "
   import torch
   from torchvision import transforms as T
   from PIL import Image
   
   img = Image.open('/data/users/peter337/Datasets/synthetic/Synscapes/Synscapes/img/rgb/1.png').convert('RGB')
   arr = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(img.size[1], img.size[0], 3) / 255.0
   print(f'Min: {arr.min():.4f}, Max: {arr.max():.4f}, Mean: {arr.mean():.4f}, Std: {arr.std():.4f}')
   # Should be in [0,1] range, mean ≈0.5, std ≈0.25
   "
   ```

2. **Reduce learning rate** in `protocol.yaml`:
   ```yaml
   training:
     lr: 0.001  # try 0.0001 if NaN occurs
   ```

3. **Restart pilot** with new config

---

### **Error: `CUDA out of memory`**

**Cause**: Batch size too large for available VRAM

**Fix**:
```bash
# Reduce batch size in protocol.yaml
training:
  base_batch_size: 8  # try 4 if OOM
```

Or run with gradient accumulation:
```bash
# (not exposed in CLI, edit protocol.yaml)
training:
  grad_accum_steps: 2  # accumulate 2 steps before backward
```

---

### **Error: `FileNotFoundError: train_coco.json`**

**Cause**: Metadata not transferred

**Fix**:
```bash
# Re-transfer from local
scp -r f:/vscode/Synthetic_Realism_Study/Datasets/cache/btl/phase0_final/ \
  peter337@hpc-login:/data/users/peter337/Datasets/cache/btl/
```

---

### **Loss not decreasing (stuck flat)**

**Cause**: Model not learning (bad data, wrong classes, frozen weights)

**Checklist**:
```bash
# 1. Verify model has requires_grad=True
python -c "
from phase1_model_training.train.models import build_model
m = build_model('yolov8', pretrained=True)
n = sum(1 for p in m.parameters() if p.requires_grad)
print(f'Trainable params: {n}')
# Should be > 50M
"

# 2. Check COCO class distribution
python -c "
import json
from pathlib import Path
coco = json.loads(Path('/data/users/peter337/Datasets/cache/btl/phase0_final/synscapes/train_coco.json').read_bytes())
cats = {}
for ann in coco['annotations']:
    cat = ann['category_id']
    cats[cat] = cats.get(cat, 0) + 1
print('Annotations per class:', cats)
# Should be: {1: car_count, 2: ped_count, 3: truck_count}
"
```

---

## Output Files

After completion, check:

```bash
ls -lh phase1_model_training/outputs/pilot/

# Expected files:
# yolov8_L1_pilot_foundation.pt      (foundational weights)
# yolov8_L1_pilot_bridged.pt         (after FC reinitialization)
# yolov8_L1_pilot_adapted.pt         (after KITTI adaptation)
# yolov8_L1_pilot_baseline.pt        (real-only baseline)
# yolov8_L1_pilot_report.json        (verdict + metrics)
```

**Review verdict**:
```bash
cat phase1_model_training/outputs/pilot/yolov8_L1_pilot_report.json | python -m json.tool
```

---

## Next Steps

### If **GO**:
1. Delete old checkpoints (optional, saves space):
   ```bash
   rm phase1_model_training/outputs/pilot/yolov8_L1_pilot_*.pt
   ```

2. Launch full Stage 1 (100 epochs, ~17.6 days):
   ```bash
   nohup torchrun --nproc_per_node=1 phase1_model_training/train/btl_stage1_foundation.py \
     --arch yolov8 --level L1 --epochs 100 --adapt_ratio 0.1 \
     > foundation_L1_full.log 2>&1 &
   ```

3. Monitor periodically:
   ```bash
   tail -f foundation_L1_full.log
   # Should see epochs 1–100, loss decreasing
   ```

### If **NO-GO**:
1. Document failure reason in a comment on the report:
   ```bash
   echo "Investigated: COCO class counts look good. Trying L3 instead." \
     >> phase1_model_training/outputs/pilot/yolov8_L1_pilot_report.json
   ```

2. Re-run with different config (see Troubleshooting)

---

## Emergency Commands

### Stop running job:
```bash
# Find the process
ps aux | grep btl_stage1

# Kill it
kill -9 <PID>
```

### Check GPU status:
```bash
nvidia-smi
# Should show GPU 0 (and GPU 1 if dual) with process info
```

### View real-time resource usage:
```bash
watch -n 1 nvidia-smi
# Press Ctrl+C to exit
```

---

## Contact / Support

If pilot fails unexpectedly:

1. **Check `pilot_L1.log`** for full error traceback
2. **Verify data integrity** (see Troubleshooting section)
3. **Run smoke test locally** (same commands, but `--smoke` flag):
   ```bash
   python phase1_model_training/train/btl_stage1_pilot.py \
     --arch yolov8 --level L1 --epochs 2 --adapt_ratio 0.1 --smoke
   ```
4. **File issue** with the full error message and logs

---

**Good luck! 🚀**
