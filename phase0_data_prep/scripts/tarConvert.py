# -*- coding: utf-8 -*-
"""
tarConvert.py
─────────────
Convert Parquet shards (from HuggingFace) to WebDataset (.tar) format.
Supports LOCAL_TEST mode: convert local COCO + images to tar without HF.
"""

import os
import json
import time
import tarfile
from io import BytesIO
from pathlib import Path

# Load .env for HF_TOKEN (same as hf_dataset_push.py)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

HF_TOKEN = os.getenv("HF_TOKEN", "")

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, create_repo

# ============================================================================
#   CONFIGURATION — Edit these variables directly
# ============================================================================

# Repository Settings
SOURCE_REPO_ID = "evanpetersen919/synthetic-realism-study"  # Where the parquets live (assuming its currently public)
TARGET_REPO_ID = "MalcolmXYZ/my-test-repo"       # Where the .tar goes - can change to wherever 

# Input/Output paths within the Repos (BTL Parquet layout — see hf_dataset_push.py)
SOURCE_DIRS = [
    "data/btl_urbansyn_7539",
    "data/btl_synscapes_7539",
    "data/btl_realdrivesim_7539",
]
TARGET_ROOT = "tar_data"

# Sharding & Testing configuration
TARGET_SAMPLES_PER_TAR = 450  # Adjust based on images to hit ~1GB per tar
TEST_MODE = False             # For testing the script, set to True
LOCAL_TEST = False            # If True: convert 20 samples only (quick test)
LOCAL_FULL = True             # If True: convert ALL local images to sharded tars
SKIP_IF_EXISTS = True         # If True: skip datasets that already have tars (resume support)

# Local temporary storage
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMP_DIR = Path("./wds_test_temp")
LOCAL_TAR_OUTPUT = PROJECT_ROOT / "Datasets/tar"  # Full conversion output
LOCAL_COCO = {
    "urbansyn": PROJECT_ROOT / "Datasets/cache/btl/hf_unified_7539/urbansyn/train_coco.json",
    "synscapes": PROJECT_ROOT / "Datasets/cache/btl/hf_unified_7539/synscapes/train_coco.json",
    "realdrivesim": PROJECT_ROOT / "Datasets/cache/btl/hf_unified_7539/realdrivesim/train_coco.json",
}
LOCAL_IMG_ROOTS = {
    "urbansyn": PROJECT_ROOT / "Datasets/synthetic/UrbanSyn",
    "synscapes": PROJECT_ROOT / "Datasets/synthetic/Synscapes",
    "realdrivesim": PROJECT_ROOT / "Datasets/synthetic/RealDriveSim",
}

# ============================================================================
#   UTILITIES
# ============================================================================

def add_bytes_to_tar(tar, filename, data_bytes):
    """Helper to write raw bytes to a tar archive."""
    tarinfo = tarfile.TarInfo(name=filename)
    tarinfo.size = len(data_bytes)
    tarinfo.mtime = int(time.time())
    tar.addfile(tarinfo, BytesIO(data_bytes))


def convert_local_to_tar(dataset_name, n_samples=50):
    """
    Convert local COCO + images to a .tar file (no HuggingFace).
    Tests the conversion logic. Returns path to created tar.
    """
    coco_path = LOCAL_COCO.get(dataset_name)
    img_root = LOCAL_IMG_ROOTS.get(dataset_name)
    if not coco_path or not coco_path.exists():
        print(f"  LOCAL_TEST: {coco_path} not found")
        return None
    if not img_root or not img_root.exists():
        print(f"  LOCAL_TEST: {img_root} not found")
        return None

    with open(coco_path) as f:
        data = json.load(f)

    img_id_to_meta = {img["id"]: img for img in data["images"]}
    ann_by_img = {}
    for ann in data.get("annotations", []):
        iid = ann["image_id"]
        ann_by_img.setdefault(iid, []).append(ann)

    out_tar = TEMP_DIR / f"{dataset_name}_local_test.tar"
    tar = tarfile.open(out_tar, "w")
    added = 0

    for img_meta in data["images"][:n_samples]:
        fname = img_meta["file_name"]
        # Handle both absolute-style and relative paths
        rel = Path(fname.replace("\\", "/"))
        if len(rel.parts) > 2:
            rel = Path(*rel.parts[2:])  # drop leading parts
        img_path = img_root / rel
        if not img_path.exists():
            continue
        try:
            img_bytes = img_path.read_bytes()
        except Exception as e:
            print(f"  Skip {fname}: {e}")
            continue

        basename = Path(fname).stem
        meta = {
            "file_name": fname,
            "annotations": ann_by_img.get(img_meta["id"], []),
            "categories": data.get("categories", []),
        }
        meta_bytes = json.dumps(meta).encode("utf-8")
        ext = Path(fname).suffix or ".png"

        add_bytes_to_tar(tar, f"{basename}{ext}", img_bytes)
        add_bytes_to_tar(tar, f"{basename}.json", meta_bytes)
        added += 1

    tar.close()
    print(f"  LOCAL_TEST: wrote {added} samples to {out_tar}")
    return out_tar


def verify_tar(tar_path, n_check=3):
    """Read back a few samples from the tar to verify it's valid."""
    with tarfile.open(tar_path) as tf:
        names = tf.getnames()
    img_names = sorted([n for n in names if not n.endswith(".json")])
    print(f"  Verify: {len(img_names)} images, {len(names) - len(img_names)} json")
    if img_names:
        with tarfile.open(tar_path) as tf:
            for n in img_names[:n_check]:
                m = tf.getmember(n)
                print(f"    {n} ({m.size} bytes)")
    return True


def convert_local_full(dataset_name):
    """
    Convert ALL local COCO + images to sharded .tar files.
    Writes to LOCAL_TAR_OUTPUT/{dataset_name}/shard_00000.tar, etc.
    """
    out_dir = LOCAL_TAR_OUTPUT / dataset_name
    if SKIP_IF_EXISTS and out_dir.exists():
        existing = list(out_dir.glob("shard_*.tar"))
        if len(existing) >= 30:  # ~20k images at 450/tar ≈ 45 shards
            est = len(existing) * TARGET_SAMPLES_PER_TAR
            print(f"  {dataset_name}: SKIP (already has {len(existing)} tars, ~{est:,} images)")
            return est

    coco_path = LOCAL_COCO.get(dataset_name)
    img_root = LOCAL_IMG_ROOTS.get(dataset_name)
    if not coco_path or not coco_path.exists():
        print(f"  {dataset_name}: COCO not found at {coco_path}")
        return 0
    if not img_root or not img_root.exists():
        print(f"  {dataset_name}: image root not found at {img_root}")
        return 0

    with open(coco_path) as f:
        data = json.load(f)

    ann_by_img = {}
    for ann in data.get("annotations", []):
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    out_dir.mkdir(parents=True, exist_ok=True)

    tar = None
    samples_in_tar = 0
    shard_idx = -1
    total_added = 0
    skipped = 0

    for i, img_meta in enumerate(data["images"]):
        fname = img_meta["file_name"]
        rel = Path(fname.replace("\\", "/"))
        if len(rel.parts) > 2:
            rel = Path(*rel.parts[2:])
        img_path = img_root / rel
        if not img_path.exists():
            skipped += 1
            continue
        try:
            img_bytes = img_path.read_bytes()
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"  Skip {fname}: {e}")
            continue

        # Start new shard if needed
        if tar is None or samples_in_tar >= TARGET_SAMPLES_PER_TAR:
            if tar is not None:
                tar.close()
            shard_idx += 1
            current_path = out_dir / f"shard_{shard_idx:05d}.tar"
            tar = tarfile.open(current_path, "w")
            samples_in_tar = 0

        basename = Path(fname).stem
        meta = {
            "file_name": fname,
            "annotations": ann_by_img.get(img_meta["id"], []),
            "categories": data.get("categories", []),
        }
        meta_bytes = json.dumps(meta).encode("utf-8")
        ext = Path(fname).suffix or ".png"

        add_bytes_to_tar(tar, f"{basename}{ext}", img_bytes)
        add_bytes_to_tar(tar, f"{basename}.json", meta_bytes)
        samples_in_tar += 1
        total_added += 1

        if (i + 1) % 2000 == 0:
            print(f"  {dataset_name}: {i+1:,} / {len(data['images']):,} processed, {total_added:,} written")

    if tar is not None:
        tar.close()

    n_shards = shard_idx + 1
    print(f"  {dataset_name}: DONE — {total_added:,} images in {n_shards} shards, {skipped} skipped")
    return total_added


# ============================================================================
#   CORE LOGIC (HuggingFace path)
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
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_TAR_OUTPUT.mkdir(parents=True, exist_ok=True)

    if LOCAL_FULL:
        print("LOCAL_FULL: converting ALL local images to sharded tars")
        print(f"Output: {LOCAL_TAR_OUTPUT}")
        print("=" * 60)
        total = 0
        for ds_name in ["synscapes", "urbansyn", "realdrivesim"]:
            print(f"\n{ds_name}:")
            total += convert_local_full(ds_name)
        print("\n" + "=" * 60)
        print(f"Complete: {total:,} total images in {LOCAL_TAR_OUTPUT}")
        return

    if LOCAL_TEST:
        print("LOCAL_TEST mode: converting 20 samples per dataset (quick test)")
        print("=" * 60)
        for ds_name in ["synscapes", "urbansyn", "realdrivesim"]:
            print(f"\n{ds_name}:")
            out = convert_local_to_tar(ds_name, n_samples=20)
            if out and out.exists():
                verify_tar(out, n_check=3)
        print("\n" + "=" * 60)
        print("LOCAL_TEST complete. Set LOCAL_FULL=True for full conversion.")
        return

    if not HF_TOKEN or "YOUR" in str(HF_TOKEN) or "HF_TOKEN" == str(HF_TOKEN).strip():
        print("ERROR: Set HF_TOKEN in .env (or export HF_TOKEN) for HuggingFace upload.")
        return

    api = HfApi(token=HF_TOKEN)
    print(f"Ensuring target repository exists: {TARGET_REPO_ID}")
    create_repo(repo_id=TARGET_REPO_ID, repo_type="dataset", token=HF_TOKEN, exist_ok=True, private=False)

    for source_dir in SOURCE_DIRS:
        finished_test = process_dataset(api, source_dir)
        if TEST_MODE and finished_test:
            print("\n" + "=" * 60)
            print("TEST MODE: Successfully created and uploaded one .tar file. Stopping script.")
            print("=" * 60)
            break


if __name__ == "__main__":
    main()