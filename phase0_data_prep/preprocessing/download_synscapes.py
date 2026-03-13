#!/usr/bin/env python3
"""
Download all 41 Synscapes chunks (~337 GB total, ~5 GB each)
"""
import os
import requests
from pathlib import Path

BASE_URL = "https://synscapes.on.liu.se/synscapes/"
OUTPUT_DIR = Path("Datasets/Synscapes")
NUM_CHUNKS = 41

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Starting Synscapes download (~337 GB total, 41 chunks)")
print(f"Output directory: {OUTPUT_DIR}\n")

for i in range(1, NUM_CHUNKS + 1):
    chunk_num = f"{i:03d}"
    filename = f"synscapes.tar.gz.{chunk_num}"
    url = f"{BASE_URL}{filename}"
    output_path = OUTPUT_DIR / filename
    
    # Check if already downloaded
    if output_path.exists():
        size_gb = output_path.stat().st_size / (1024**3)
        print(f"[{i}/{NUM_CHUNKS}] {filename} (already exists: {size_gb:.2f} GB, skipping)")
        continue
    
    print(f"[{i}/{NUM_CHUNKS}] Downloading {filename}...", end="", flush=True)
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Write to file with progress
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        
        size_gb = output_path.stat().st_size / (1024**3)
        print(f" OK ({size_gb:.2f} GB)")
    except Exception as e:
        print(f" FAILED")
        print(f"  Error: {e}")
        # Remove incomplete file
        if output_path.exists():
            output_path.unlink()

print(f"\n✓ Download complete!")
print(f"Next: Extract with: cd Datasets/Synscapes && cat synscapes.tar.gz.* | tar xvz")
