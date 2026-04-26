import torch
import os
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models import resnet50, ResNet50_Weights
from pathlib import Path

# Set up paths relative to this script
script_dir = Path(__file__).parent
weights_dir = script_dir / "weights"
weights_dir.mkdir(exist_ok=True)

print(f"--- BTL Weight Acquisition Tool ---")
print(f"Target directory: {weights_dir.resolve()}")

# 1. Faster R-CNN Weights
f_pth = weights_dir / "fasterrcnn_resnet50_fpn_v2.pth"
if not f_pth.exists():
    print("\n[1/2] Downloading Faster R-CNN v2 weights...")
    try:
        f_weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        # This uses the torchvision API to pull the state dict
        state = f_weights.get_state_dict(progress=True)
        torch.save(state, f_pth)
        print(f"SUCCESS: Saved to {f_pth.name}")
    except Exception as e:
        print(f"FAILED: {e}")
else:
    print(f"\n[1/2] {f_pth.name} already exists. Skipping.")

# 2. ResNet-50 Weights (for DINO)
r_pth = weights_dir / "resnet50_imagenet.pth"
if not r_pth.exists():
    print("\n[2/2] Downloading ResNet-50 ImageNet weights...")
    try:
        r_weights = ResNet50_Weights.DEFAULT
        state = r_weights.get_state_dict(progress=True)
        torch.save(state, r_pth)
        print(f"SUCCESS: Saved to {r_pth.name}")
    except Exception as e:
        print(f"FAILED: {e}")
else:
    print(f"\n[2/2] {r_pth.name} already exists. Skipping.")

print("\n--- DONE ---")
print("Weights are now in place. You can now re-run your sbatch command.")
