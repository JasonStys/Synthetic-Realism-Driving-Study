# -*- coding: utf-8 -*-
"""
hf_parquet_to_wds_test.py
─────────────────────────
Test script to download Parquet shards, convert to WebDataset (.tar), 
and upload exactly ONE .tar file to verify the pipeline.
"""

import os
import json
import time
import tarfile
from io import BytesIO
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, create_repo

# ============================================================================
#   CONFIGURATION — Edit these variables directly
# ============================================================================

# 1. Your Hugging Face Write Token (Get it at https://huggingface.co/settings/tokens)
HF_TOKEN = "HF_TOKEN" # TODO: Add your Hugging Face Write Token here

# 2. Repository Settings
SOURCE_REPO_ID = "evanpetersen919/synthetic-realism-study"  # Where the parquets live (assuming its currently public)
TARGET_REPO_ID = "MalcolmXYZ/my-test-repo"       # Where the .tar goes - can change to wherever 

# Input/Output paths within the Repos
SOURCE_DIRS = ["data/presil", "data/realdrivesim", "data/synscapes"]
TARGET_ROOT = "tar_data"

# Sharding & Testing configuration
TARGET_SAMPLES_PER_TAR = 450  # Adjust based on images to hit ~1GB per tar
TEST_MODE = False             # For testing the script, set to True

# Local temporary storage
TEMP_DIR = Path("./wds_test_temp")

# ============================================================================
#   UTILITIES
# ============================================================================

def add_bytes_to_tar(tar, filename, data_bytes):
    """Helper to write raw bytes to a tar archive."""
    tarinfo = tarfile.TarInfo(name=filename)
    tarinfo.size = len(data_bytes)
    tarinfo.mtime = int(time.time())
    tar.addfile(tarinfo, BytesIO(data_bytes))

# ============================================================================
#   CORE LOGIC
# ============================================================================

def process_dataset(api, source_dir):
    """Converts data and returns True if a test upload completed."""
    dataset_name = source_dir.split("/")[-1]
    target_dir = f"{TARGET_ROOT}/{dataset_name}"
    
    print(f"\n{'='*60}\n Checking: {dataset_name}\n{'='*60}")
    
    # 1. Get parquet files from the SOURCE repo
    try:
        all_files = api.list_repo_files(repo_id=SOURCE_REPO_ID, repo_type="dataset")
    except Exception as e:
        print(f"Could not read from source repo {SOURCE_REPO_ID}: {e}")
        return False

    parquet_files = sorted([f for f in all_files if f.startswith(source_dir) and f.endswith(".parquet")])
    
    if not parquet_files:
        print(f"  No parquet files found in {source_dir}.")
        return False

    current_tar_path = TEMP_DIR / f"{dataset_name}_test.tar"
    tar = tarfile.open(current_tar_path, "w")
    samples_in_current_tar = 0
    
    # 2. Iterative processing
    for idx, hf_parquet_path in enumerate(parquet_files):
        print(f"  Downloading {hf_parquet_path.split('/')[-1]}...")
        
        # Download from SOURCE
        local_parquet = hf_hub_download(
            repo_id=SOURCE_REPO_ID,
            filename=hf_parquet_path,
            repo_type="dataset",
            cache_dir=TEMP_DIR,
            token=HF_TOKEN # Token used just in case source is private
        )

        df = pq.read_table(local_parquet).to_pandas()
        
        for _, row in df.iterrows():
            basename = Path(row["file_name"]).stem
            img_bytes = row["image"]["bytes"]
            
            meta = {
                "file_name": row["file_name"],
                "annotations": json.loads(row["coco_annotations"]),
                "categories": json.loads(row["categories"])
            }
            meta_bytes = json.dumps(meta).encode("utf-8")
            img_ext = Path(row["file_name"]).suffix or ".png"
            
            add_bytes_to_tar(tar, f"{basename}{img_ext}", img_bytes)
            add_bytes_to_tar(tar, f"{basename}.json", meta_bytes)
            
            samples_in_current_tar += 1
            
            # 3. If test tar is full, upload it and STOP
            if samples_in_current_tar >= TARGET_SAMPLES_PER_TAR:
                tar.close()
                tar_name = f"{dataset_name}_test_00000.tar"
                hf_tar_path = f"{target_dir}/{tar_name}"
                
                print(f"\n  ✅ Test Tar Full ({samples_in_current_tar} samples).")
                print(f"  -> Uploading {tar_name} to {TARGET_REPO_ID}...")
                
                api.upload_file(
                    path_or_fileobj=str(current_tar_path),
                    path_in_repo=hf_tar_path,
                    repo_id=TARGET_REPO_ID,
                    repo_type="dataset"
                )
                
                # Cleanup
                os.remove(current_tar_path)
                os.remove(local_parquet)
                print(f"  ✅ Upload complete! Verify here: https://huggingface.co/datasets/{TARGET_REPO_ID}")
                
                if TEST_MODE:
                    return True # Signals the main loop to stop

        os.remove(local_parquet)
        del df

    tar.close()
    if os.path.exists(current_tar_path):
        os.remove(current_tar_path)
    return False

# ============================================================================
#   MAIN
# ============================================================================

def main():
    if "YOUR_WRITE_TOKEN_HERE" in HF_TOKEN:
        print("ERROR: Please paste your real HF Write Token into the script configuration.")
        return

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=HF_TOKEN)

    # Automatically create your target test repo if it doesn't exist
    print(f"Ensuring target repository exists: {TARGET_REPO_ID}")
    create_repo(repo_id=TARGET_REPO_ID, repo_type="dataset", token=HF_TOKEN, exist_ok=True, private=False)

    for source_dir in SOURCE_DIRS:
        finished_test = process_dataset(api, source_dir)
        if TEST_MODE and finished_test:
            print("\n" + "="*60)
            print("TEST MODE: Successfully created and uploaded one .tar file. Stopping script.")
            print("="*60)
            break

if __name__ == "__main__":
    main()