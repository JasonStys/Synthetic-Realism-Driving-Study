# -*- coding: utf-8 -*-
"""
hf_dataset_push.py
──────────────────
Push all three synthetic datasets into ONE private HuggingFace repo.
Each dataset goes into its own subfolder:
    data/presil/
    data/realdrivesim/
    data/synscapes/

Teammate download (one command):
    from huggingface_hub import snapshot_download
    snapshot_download("evanpetersen919/synthetic-realism-study",
                      repo_type="dataset", local_dir="./data")

⚠ PRIVATE repo — teammates must be added as collaborators:
    huggingface.co/evanpetersen919/synthetic-realism-study/settings → Members

Licensing note: PreSIL (GTA V), Synscapes, and RealDriveSim are third-party
datasets with redistribution restrictions. Keep this repo PRIVATE.

Requirements:
    pip install huggingface_hub pyarrow pandas python-dotenv

Run:
    python hf_dataset_push.py
"""

import os
import gc
import json
import time
import queue
import threading
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load credentials from .env file
load_dotenv()

# ============================================================================
#   CONFIGURATION — only edit these
# ============================================================================

HF_TOKEN    = os.getenv("HF_TOKEN")             # huggingface.co/settings/tokens (write access)
HF_USERNAME = os.getenv("HF_USERNAME")          # your HuggingFace username
REPO_ID     = f"{HF_USERNAME}/synthetic-realism-study"  # single private repo for all 3 datasets
PRIVATE     = False                             # Gated (not private) — access requires approval, no storage cap

# Root of your workspace (where Datasets/ folder lives)
WORKSPACE_ROOT = Path(r"F:\vscode\Synthetic_Realism_Study")

# Phase 0 FID trio (PreSIL / Synscapes / RealDriveSim)
DATASETS_PHASE0 = [
    {
        "name":            "PreSIL",
        "hf_folder":       "data/presil",
        "image_paths_txt": "phase0_data_prep/scripts/splits/gta_presil/train_image_paths.txt",
        "coco_json":       "phase0_data_prep/scripts/splits/gta_presil/train_coco.json",
    },
    {
        "name":            "RealDriveSim",
        "hf_folder":       "data/realdrivesim",
        "image_paths_txt": "phase0_data_prep/scripts/splits/realdrivesim/train_image_paths.txt",
        "coco_json":       "phase0_data_prep/scripts/splits/realdrivesim/train_coco.json",
    },
    {
        "name":            "Synscapes",
        "hf_folder":       "data/synscapes",
        "image_paths_txt": "phase0_data_prep/scripts/splits/synscapes/train_image_paths.txt",
        "coco_json":       "phase0_data_prep/scripts/splits/synscapes/train_coco.json",
    },
]

# BTL equal-volume (~UNIFIED_N from protocol_constants.yaml) — run
#   python phase0_data_prep/scripts/btl_balance_hf_slice.py --workspace <root> --out-dir Datasets/cache/btl/hf_unified_7539
# then push with:  set HF_PUSH_BTL_UNIFIED=1  (Windows) or  export HF_PUSH_BTL_UNIFIED=1
DATASETS_BTL_UNIFIED = [
    {
        "name":            "UrbanSyn_BTL7539",
        "hf_folder":       "data/btl_urbansyn_7539",
        "image_paths_txt": "Datasets/cache/btl/hf_unified_7539/urbansyn/train_image_paths.txt",
        "coco_json":       "Datasets/cache/btl/hf_unified_7539/urbansyn/train_coco.json",
    },
    {
        "name":            "Synscapes_BTL7539",
        "hf_folder":       "data/btl_synscapes_7539",
        "image_paths_txt": "Datasets/cache/btl/hf_unified_7539/synscapes/train_image_paths.txt",
        "coco_json":       "Datasets/cache/btl/hf_unified_7539/synscapes/train_coco.json",
    },
    {
        "name":            "RealDriveSim_BTL7539",
        "hf_folder":       "data/btl_realdrivesim_7539",
        "image_paths_txt": "Datasets/cache/btl/hf_unified_7539/realdrivesim/train_image_paths.txt",
        "coco_json":       "Datasets/cache/btl/hf_unified_7539/realdrivesim/train_coco.json",
    },
]

USE_BTL_UNIFIED = os.getenv("HF_PUSH_BTL_UNIFIED", "").lower() in ("1", "true", "yes")
DATASETS = DATASETS_BTL_UNIFIED if USE_BTL_UNIFIED else DATASETS_PHASE0

CHUNK_SIZE       = 100    # images per Parquet shard (~250MB each, less likely to timeout)
ROW_GROUP_SIZE   = 50
NUM_READ_WORKERS = 8     # parallel image reads per shard

TEMP_DIR      = "./hf_push_temp"
PROGRESS_FILE = "./phase0_data_prep/hf_upload_progress.json"

# Hard wall-clock deadline per upload attempt (seconds).
# This wraps the entire upload_file call in a separate thread so a stalled-but-alive
# connection (which never triggers the socket idle timeout) still gets killed.
UPLOAD_WALL_TIMEOUT = 720   # 12 minutes per attempt

# How long queue.put/get will wait before checking shutdown state (seconds).
# Keeps both pipeline threads responsive to freezes on the other side.
QUEUE_POLL_INTERVAL = 30

# Pause between successful shard uploads (seconds).
# Gives the HF server time to fully finalize each LFS commit before the next
# upload starts, which prevents the "stuck at 99%" commit-hang.
INTER_SHARD_DELAY = 4

# ============================================================================
#   PROGRESS
# ============================================================================

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_progress(progress):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2)

# ============================================================================
#   COCO ANNOTATIONS
# ============================================================================

def load_coco_annotations(coco_path):
    """
    Returns:
        ann_by_fname  : dict  filename → list of annotation dicts
        categories    : list  of category dicts  [{id, name, supercategory}, ...]
        image_info    : dict  image_id → {file_name, width, height}
    """
    print(f"  Loading COCO annotations: {Path(coco_path).name}")
    with open(coco_path, "r") as f:
        coco = json.load(f)

    categories = coco.get("categories", [])
    image_info = {img["id"]: img for img in coco.get("images", [])}

    ann_by_id = {}
    for ann in coco.get("annotations", []):
        ann_by_id.setdefault(ann["image_id"], []).append(ann)

    # key by filename for fast lookup
    ann_by_fname = {}
    for img_id, img in image_info.items():
        fname = Path(img["file_name"]).name
        ann_by_fname[fname] = ann_by_id.get(img_id, [])

    print(f"    {len(image_info):,} images  |  "
          f"{len(coco.get('annotations', [])):,} annotations  |  "
          f"{len(categories)} categories")
    return ann_by_fname, categories, image_info

# ============================================================================
#   PARQUET WRITING
# ============================================================================

def write_shard(rows, output_path):
    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        output_path,
        row_group_size=ROW_GROUP_SIZE,
        use_dictionary=False,
        compression="snappy",
        write_statistics=True,
        data_page_size=1024 * 1024,
    )
    del df, table
    gc.collect()

# ============================================================================
#   UPLOAD WITH RETRY  +  WALL-CLOCK DEADLINE
# ============================================================================

def upload_file(api, local_path, hf_path, max_retries=6):
    """Upload with retry.

    Each attempt runs inside a private ThreadPoolExecutor so we can impose a
    true wall-clock deadline (UPLOAD_WALL_TIMEOUT) via future.result(timeout=).
    This catches the most common freeze mode: a stalled-but-alive TCP connection
    that would otherwise hang indefinitely.
    """
    for attempt in range(1, max_retries + 1):
        with ThreadPoolExecutor(max_workers=1) as _pool:
            _future = _pool.submit(
                api.upload_file,
                path_or_fileobj=local_path,
                path_in_repo=hf_path,
                repo_id=REPO_ID,
                repo_type="dataset",
            )
            try:
                _future.result(timeout=UPLOAD_WALL_TIMEOUT)  # wall-clock deadline (suspenders)
                return True
            except TimeoutError:
                print(f"\n    Attempt {attempt}/{max_retries} WALL-CLOCK TIMEOUT "
                      f"({UPLOAD_WALL_TIMEOUT}s) — cancelling and retrying")
                _future.cancel()
            except Exception as e:
                print(f"\n    Attempt {attempt}/{max_retries} failed: {e}")

        if attempt < max_retries:
            wait = min(60 * attempt, 300)  # 60 s, 120 s … 300 s cap
            print(f"    Retrying in {wait}s...")
            time.sleep(wait)
    return False

# ============================================================================
#   PER-DATASET PUSH
# ============================================================================

def push_dataset(ds_cfg, api, progress):
    """Upload one synthetic dataset into its subfolder within the shared repo.

    Uses a two-thread pipeline so shard N+1 is built while shard N uploads.
    Images within each shard are read in parallel via a ThreadPoolExecutor.
    """
    name       = ds_cfg["name"]
    hf_folder  = ds_cfg["hf_folder"]
    paths_txt  = WORKSPACE_ROOT / ds_cfg["image_paths_txt"]
    coco_path  = WORKSPACE_ROOT / ds_cfg["coco_json"]

    print()
    print("=" * 60)
    print(f"  {name}  ->  {REPO_ID}/{hf_folder}")
    print("=" * 60)

    ann_by_fname, categories, image_info = load_coco_annotations(coco_path)
    categories_json = json.dumps(categories)

    print(f"\n  Uploading COCO annotation file...")
    ok = upload_file(api, str(coco_path), f"{hf_folder}/annotations/train_coco.json")
    print(f"  {'Done' if ok else 'Failed'}\n")

    with open(paths_txt, "r") as f:
        image_paths = [WORKSPACE_ROOT / line.strip() for line in f if line.strip()]
    print(f"  {len(image_paths):,} images found on disk")

    num_shards  = (len(image_paths) + CHUNK_SIZE - 1) // CHUNK_SIZE
    split_key   = name
    resume_from = progress.get(split_key, 0)
    print(f"  {num_shards} shards of {CHUNK_SIZE}, resuming from #{resume_from}\n")

    upload_errors = []
    uploaded_count = 0

    # Shared shutdown flag — either thread can signal the other to stop cleanly.
    shutdown = threading.Event()

    # Queue connects builder thread → uploader thread.
    # maxsize=2 keeps at most 2 finished-but-not-yet-uploaded shards on disk.
    build_q = queue.Queue(maxsize=2)

    # ------------------------------------------------------------------
    # Helper: put with timeout so builder never blocks forever if uploader froze
    # ------------------------------------------------------------------
    def _q_put(item):
        """Put item onto build_q, polling shutdown every QUEUE_POLL_INTERVAL s."""
        while not shutdown.is_set():
            try:
                build_q.put(item, timeout=QUEUE_POLL_INTERVAL)
                return True
            except queue.Full:
                pass  # uploader is slow/stuck — retry or bail on shutdown
        return False  # shutdown signalled while waiting

    # ------------------------------------------------------------------
    # Builder thread: read images (parallel) + write parquet, then enqueue
    # ------------------------------------------------------------------
    def _read_one(img_path):
        try:
            with open(img_path, "rb") as fh:
                return img_path.name, fh.read(), None
        except Exception as exc:
            return img_path.name, None, str(exc)

    def builder():
        try:
            for chunk_idx in range(resume_from, num_shards):
                if shutdown.is_set():
                    break

                shard_name  = f"train-{chunk_idx:05d}-of-{num_shards:05d}.parquet"
                hf_path     = f"{hf_folder}/{shard_name}"
                local_path  = os.path.join(TEMP_DIR, f"{name}_{chunk_idx}.parquet")
                chunk_paths = image_paths[chunk_idx * CHUNK_SIZE : (chunk_idx + 1) * CHUNK_SIZE]

                rows = []
                try:
                    with ThreadPoolExecutor(max_workers=NUM_READ_WORKERS) as pool:
                        for fname, img_bytes, err in (
                            f.result() for f in as_completed(
                                pool.submit(_read_one, p) for p in chunk_paths
                            )
                        ):
                            if err:
                                print(f"\n    Skipping {fname}: {err}")
                            else:
                                rows.append({
                                    "file_name":        fname,
                                    "image":            {"bytes": img_bytes},
                                    "coco_annotations": json.dumps(ann_by_fname.get(fname, [])),
                                    "categories":       categories_json,
                                })

                    write_shard(rows, local_path)
                    del rows
                    shard_mb = os.path.getsize(local_path) / 1e6
                    _q_put((chunk_idx, shard_name, hf_path, local_path, shard_mb))
                except Exception as exc:
                    rows = None
                    gc.collect()
                    print(f"\n  Build failed for shard {chunk_idx}: {exc}")
                    _q_put((chunk_idx, shard_name, hf_path, None, 0))
        finally:
            # Sentinel is ALWAYS sent — even on unhandled exception or shutdown.
            # Without this guarantee, uploader blocks forever on build_q.get().
            build_q.put(None)

    # ------------------------------------------------------------------
    # Uploader thread: consume queue and push to HuggingFace
    # ------------------------------------------------------------------
    def uploader():
        nonlocal uploaded_count
        while True:
            # Poll with timeout so we don't block forever if builder died
            # without sending the sentinel (race between try/finally and crash).
            item = None
            while item is None and not shutdown.is_set():
                try:
                    item = build_q.get(timeout=QUEUE_POLL_INTERVAL)
                except queue.Empty:
                    if not build_thread.is_alive() and build_q.empty():
                        # Builder exited AND queue is empty — we're done
                        print("\n  [uploader] builder exited with empty queue, stopping.")
                        return

            if item is None:
                break  # received sentinel

            chunk_idx, shard_name, hf_path, local_path, shard_mb = item
            print(f"  [{chunk_idx+1:>4}/{num_shards}] {shard_name}  "
                  f"{shard_mb:.0f}MB", end="  ", flush=True)
            if local_path is None:
                print("[FAIL] (build failed)")
                upload_errors.append(hf_path)
                continue
            ok = upload_file(api, local_path, hf_path)
            if ok:
                print("[OK]")
                uploaded_count += 1
                progress[split_key] = chunk_idx + 1
                save_progress(progress)
                time.sleep(INTER_SHARD_DELAY)
            else:
                print("[FAIL]")
                upload_errors.append(hf_path)
            if os.path.exists(local_path):
                os.remove(local_path)

    build_thread  = threading.Thread(target=builder,  daemon=True, name=f"builder-{name}")
    upload_thread = threading.Thread(target=uploader, daemon=True, name=f"uploader-{name}")
    build_thread.start()
    upload_thread.start()

    # Join with a generous but finite timeout so the main thread never hangs silently.
    # Each shard can take up to UPLOAD_WALL_TIMEOUT * max_retries + backoff at worst.
    thread_deadline = num_shards * (UPLOAD_WALL_TIMEOUT + 300) + 600
    build_thread.join(timeout=thread_deadline)
    upload_thread.join(timeout=thread_deadline)

    if build_thread.is_alive() or upload_thread.is_alive():
        print(f"\n  WARNING: pipeline threads still alive after {thread_deadline}s deadline — "
              f"signalling shutdown. build_alive={build_thread.is_alive()} "
              f"upload_alive={upload_thread.is_alive()}")
        shutdown.set()
        build_thread.join(timeout=120)
        upload_thread.join(timeout=120)

    print(f"\n  {name} done — uploaded: {uploaded_count}  "
          f"skipped: {resume_from}  failed: {len(upload_errors)}")
    if upload_errors:
        print(f"  Failed shards (re-run to retry): {upload_errors}")
    print(f"  https://huggingface.co/datasets/{REPO_ID}/{hf_folder}")

# ============================================================================
#   MAIN
# ============================================================================

def main():
    if not HF_TOKEN or "YOUR_TOKEN" in str(HF_TOKEN):
        print("ERROR: Set HF_TOKEN in the .env file.")
        return
    if not HF_USERNAME or "YourUsername" in str(HF_USERNAME):
        print("ERROR: Set HF_USERNAME in the .env file.")
        return

    os.makedirs(TEMP_DIR, exist_ok=True)
    api      = HfApi(token=HF_TOKEN)
    progress = load_progress()

    # Create the single shared private repo once
    try:
        api.create_repo(repo_id=REPO_ID, repo_type="dataset",
                        private=PRIVATE, exist_ok=True)
        vis = "private" if PRIVATE else "gated/public"
        print(f"Repo ready ({vis}): https://huggingface.co/datasets/{REPO_ID}")
        print(f"Add teammates: https://huggingface.co/{REPO_ID}/settings\n")
    except Exception as e:
        print(f"Could not create/access repo: {e}")
        return

    for ds_cfg in DATASETS:
        push_dataset(ds_cfg, api, progress)

    print(f"\n{'=' * 60}")
    print("All datasets pushed to one repo.")
    print(f"  {REPO_ID}")
    print("Teammates: add them as collaborators in repo settings.")
    print("Download:  snapshot_download(REPO_ID, repo_type='dataset')")
    print("=" * 60)


if __name__ == "__main__":
    main()
