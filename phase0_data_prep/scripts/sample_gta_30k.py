#!/usr/bin/env python3
"""
Simple GTA 30k sampler.
Takes all 22k clear images + fills remaining ~8k slots with random non-clear.
"""
import os
import shutil
import random
import pandas as pd
from pathlib import Path

# Config
GTA_IMG_DIR = Path("Datasets/GTA/images/image_2")
GTA_CALIB_DIR = Path("Datasets/GTA/images/calib")
GTA_LABELS_DIR = Path("Datasets/GTA/images/label_2")
CSV_FILE = Path("gta_weather_labels.csv")

OUTPUT_DIR = Path("gta_30k")
OUTPUT_IMG = OUTPUT_DIR / "image_2"
OUTPUT_CALIB = OUTPUT_DIR / "calib"
OUTPUT_LABELS = OUTPUT_DIR / "label_2"

TARGET = 30000

# Create output dirs
OUTPUT_IMG.mkdir(parents=True, exist_ok=True)
OUTPUT_CALIB.mkdir(parents=True, exist_ok=True)
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

print(f"Loading weather labels from {CSV_FILE}...")
df = pd.read_csv(CSV_FILE)

# Separate by weather
clear_imgs = df[df['label'].str.startswith('clear_')]['filename'].tolist()
non_clear_imgs = df[~df['label'].str.startswith('clear_')]['filename'].tolist()

print(f"Clear images: {len(clear_imgs)}")
print(f"Non-clear images: {len(non_clear_imgs)}")

# Strategy: take all clear, fill rest with random non-clear
selected = clear_imgs.copy()
remaining_slots = TARGET - len(selected)

if remaining_slots > 0:
    if len(non_clear_imgs) < remaining_slots:
        print(f"WARNING: Only {len(non_clear_imgs)} non-clear available, need {remaining_slots}")
        selected.extend(non_clear_imgs)
    else:
        selected.extend(random.sample(non_clear_imgs, remaining_slots))

print(f"Total selected: {len(selected)}")

# Copy files
print(f"\nCopying to {OUTPUT_DIR}...")
for idx, filename in enumerate(selected):
    # Image
    src_img = GTA_IMG_DIR / filename
    if src_img.exists():
        shutil.copy2(src_img, OUTPUT_IMG / filename)
    
    # Calibration (if exists)
    base = filename.replace('.png', '.txt')
    src_calib = GTA_CALIB_DIR / base
    if src_calib.exists():
        shutil.copy2(src_calib, OUTPUT_CALIB / base)
    
    # Label (if exists)
    src_label = GTA_LABELS_DIR / base
    if src_label.exists():
        shutil.copy2(src_label, OUTPUT_LABELS / base)
    
    if (idx + 1) % 5000 == 0:
        print(f"  {idx + 1}/{len(selected)}")

print(f"✓ Done! Sampled {len(selected)} images to {OUTPUT_DIR}")
print(f"  - Images: {OUTPUT_IMG}")
print(f"  - Calib:  {OUTPUT_CALIB}")
print(f"  - Labels: {OUTPUT_LABELS}")
