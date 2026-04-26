# -*- coding: utf-8 -*-
"""
compare_scales.py — Data-driven focal length mismatch diagnostic for all datasets.
Performs a high-sample-count assessment (1000+ images) of Car heights.
"""

import io
import json
import logging
import tarfile
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

KITTI_TO_BTL = {"Car": 1, "Van": 1}
COHORTS = ["synscapes", "urbansyn", "realdrivesim"]

def get_shard_heights_robust(shard_dir: Path, num_images: int = 1000):
    tars = sorted(list(shard_dir.glob("*.tar")))
    if not tars:
        return []

    heights = []
    images_processed = 0
    
    # Analyze multiple shards to get a representative geographical/scene sample
    for tar_path in tars:
        if images_processed >= num_images: break
        try:
            with tarfile.open(tar_path, "r") as tar:
                # We iterate through all members in the shard until num_images is reached
                ann_members = [m for m in tar.getmembers() if m.name.endswith(".ann.json")]
                for member in ann_members:
                    f = tar.extractfile(member)
                    if f:
                        data = json.load(f)
                        # Assess EVERY annotation in the image
                        for a in data.get("annotations", []):
                            if a.get("category_id") == 1: # Car
                                _, _, _, h = a["bbox"]
                                # Filter: KITTI Moderate starts at 25px height. 
                                # Using 15px floor to capture distants without noise.
                                if h > 15: heights.append(h)
                        
                        images_processed += 1
                        if images_processed >= num_images: break
            
            log.info(f"Progress: Processed {images_processed} images in {shard_dir.name}...")
        except Exception as e:
            log.warning(f"Error reading {tar_path}: {e}")
            continue
    
    return heights

def get_kitti_heights_robust(data_dir: Path, num_images: int = 1500):
    lbl_dir = data_dir / "real" / "kitti" / "training" / "label_2"
    files = sorted(list(lbl_dir.glob("*.txt")))[:num_images]
    
    heights = []
    for f in files:
        lines = f.read_text().strip().splitlines()
        for line in lines:
            parts = line.split()
            if parts[0] in KITTI_TO_BTL:
                h = float(parts[7]) - float(parts[5])
                if h > 15: heights.append(h)
    
    return heights

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Datasets", type=str)
    # Increase samples to 1000 per synthetic set and 1500 for KITTI
    ap.add_argument("--samples", default=1000, type=int)
    args = ap.parse_args()
    
    data_path = Path(args.data_dir).resolve()
    
    print("\n=== ROBUST MULTI-DATASET SCALE DIAGNOSTIC ===")
    print(f"Sample limit: {args.samples} images per cohort")
    
    kit_h = get_kitti_heights_robust(data_path, num_images=1500)
    if not kit_h:
        log.error("Failed to collect KITTI samples.")
        return
    m_kit = np.mean(kit_h)
    print(f"KITTI Mean Car Height:     {m_kit:.2f} px (N={len(kit_h)} boxes)")
    print("-" * 50)
    
    for cohort in COHORTS:
        shard_dir = data_path / "cache" / "btl" / "phase0_final" / cohort
        syn_h = get_shard_heights_robust(shard_dir, num_images=args.samples)
        
        if not syn_h:
            print(f"{cohort:15}: NOT FOUND")
            continue
            
        m_syn = np.mean(syn_h)
        ratio = m_kit / m_syn
        print(f"{cohort:15}: Mean={m_syn:6.2f}px | Scale={ratio:.4f}x | (N={len(syn_h)} boxes)")

    print("=============================================\n")

if __name__ == "__main__":
    main()
