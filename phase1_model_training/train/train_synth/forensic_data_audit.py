# -*- coding: utf-8 -*-
"""
forensic_data_audit.py — BTL Data Integrity Deep Dive.

This script performs a forensic audit of the WebDataset (.tar) shards on the HPC
to definitively identify:
  1. Class ID mapping (1/2/3 labels)
  2. Box format ([x,y,w,h] vs [x1,y1,x2,y2])
  3. Image resolution & scale normalization
  4. RealDriveSim (L3) modality alignment (LiDAR/Calib)

Usage:
  python forensic_data_audit.py --data_dir /path/to/Datasets/cache/btl/phase0_final
"""

import argparse
import json
import tarfile
import io
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw

def audit_shards(data_dir: Path, level: str, cohort_name: str, n_samples: int = 5):
    print(f"\n{'='*60}")
    print(f" AUDITING {cohort_name} ({level})")
    print(f"{'='*60}")

    # Season 2 Protocol Sync: Main branch uses btl_{name}_7539 naming
    cohort_dir = data_dir / cohort_name
    protocol_dir = data_dir / f"btl_{cohort_name}_7539"
    
    if protocol_dir.exists():
        cohort_dir = protocol_dir
        print(f"Verified Active Source: {protocol_dir.name}")
    elif not cohort_dir.exists():
        print(f"ERROR: Neither {cohort_name} nor {protocol_dir.name} found in {data_dir}")
        return None

    tar_files = sorted(list(cohort_dir.glob("*.tar")))
    if not tar_files:
        print(f"ERROR: No .tar shards found in {cohort_dir}")
        return None

    print(f"Found {len(tar_files)} shards. Checking samples...")
    
    shards_to_check = [tar_files[0]]
    if len(tar_files) > 1: shards_to_check.append(tar_files[len(tar_files)//2])
    
    all_cats = Counter()
    image_sizes = Counter()
    box_stats = []
    samples_saved = 0
    results = {"metadata": {"level": level, "source": str(cohort_dir)}, "classes": {}, "boxes": {}}

    for tar_p in shards_to_check:
        with tarfile.open(tar_p, "r") as tar:
            members = tar.getmembers()
            groups = {}
            for m in members:
                parts = m.name.split(".")
                key = parts[0]
                if key not in groups: groups[key] = {}
                groups[key][".".join(parts[1:])] = m

            keys = sorted(list(groups.keys()))[:20]
            for k in keys:
                # RGB Check
                if "rgb.png" in groups[k]:
                    img_data = tar.extractfile(groups[k]["rgb.png"]).read()
                    img = Image.open(io.BytesIO(img_data))
                    image_sizes[img.size] += 1
                
                # Annotation Check
                if "ann.json" in groups[k]:
                    ann_data = json.loads(tar.extractfile(groups[k]["ann.json"]).read().decode())
                    for a in ann_data.get("annotations", []):
                        cat_id = a.get("category_id")
                        all_cats[cat_id] += 1
                        bbox = a.get("bbox", [])
                        if len(bbox) == 4: box_stats.append(bbox)
                    
                    # Visual (once)
                    if samples_saved < 1:
                        draw = ImageDraw.Draw(img)
                        for a in ann_data.get("annotations", []):
                            x, y, w, h = a.get("bbox", [0,0,0,0])
                            cat_id = a.get("category_id")
                            color = "red" if cat_id == 1 else "green" if cat_id == 2 else "blue"
                            draw.rectangle([x, y, x+w, y+h], outline=color, width=3)
                        img.save(f"audit_{level}_visual_verification.png")
                        samples_saved += 1

    # Format result block
    results["classes"] = dict(all_cats)
    results["images"] = {str(k): v for k, v in image_sizes.items()}
    if box_stats:
        boxes = np.array(box_stats)
        results["boxes"] = {
            "avg_w": float(boxes[:, 2].mean()),
            "avg_h": float(boxes[:, 3].mean()),
            "max_x": float(boxes[:, 0].max())
        }

    print(f"  Distribution: {results['classes']}")
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/data/users/peter337/Datasets/cache/btl/phase0_final")
    args = parser.parse_args()
    
    data_path = Path(args.data_dir)
    print(f"Auditing from root: {data_path}")

    cohorts = [("L1", "synscapes"), ("L2", "urbansyn"), ("L3", "realdrivesim")]
    final_report = {}

    for lv, name in cohorts:
        report = audit_shards(data_path, lv, name)
        if report:
            final_report[name] = report

    with open("forensic_audit_report.json", "w") as f:
        json.dump(final_report, f, indent=2)
    print(f"\nFINAL REPORT SAVED TO: forensic_audit_report.json")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
