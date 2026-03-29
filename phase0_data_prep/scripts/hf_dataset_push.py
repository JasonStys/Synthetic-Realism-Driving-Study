# -*- coding: utf-8 -*-
"""
hf_dataset_push.py
──────────────────
Push the three BTL synthetic cohorts into ONE private HuggingFace repo as
Parquet-encoded image datasets, ready for use in training pipelines.

HF folder layout
────────────────
    data/btl_urbansyn_7539/         ← L2 UrbanSyn  (N = 7,539)
    data/btl_synscapes_7539/        ← L1 Synscapes  (N = 7,539)
    data/btl_realdrivesim_7539/     ← L3 RealDriveSim (N = 7,539)

Each folder contains:
    annotations/train_coco.json     raw COCO file (images + annotations)
    train-00000-of-NNNNN.parquet    image shards; each row has:
        file_name         str   relative path within the dataset
        image             dict  {"bytes": <png/jpg bytes>}
        coco_annotations  str   JSON list of COCO annotation dicts for this image
        categories        str   JSON list of COCO category dicts
        dataset_name      str   "UrbanSyn" / "Synscapes" / "RealDriveSim"
        btl_level         str   "L1" / "L2" / "L3"
        unified_n         int   7539  (protocol volume cap)
        scale_normalized  bool  True if btl_scale_normalize.py has been applied

Prerequisite pipeline
─────────────────────
    1. btl_balance_hf_slice.py  -- builds Datasets/cache/btl/hf_unified_7539/
    2. btl_scale_normalize.py   -- (optional) shifts median bbox area to 3,632 px²
    3. THIS SCRIPT              -- pushes to HuggingFace

Teammate download (one command)
───────────────────────────────
    from huggingface_hub import snapshot_download
    snapshot_download("evanpetersen919/synthetic-realism-study",
                      repo_type="dataset", local_dir="./data")

Licensing note
──────────────
UrbanSyn, Synscapes, and RealDriveSim are third-party datasets with
redistribution restrictions. Keep this repo PRIVATE or GATED.

Requirements
────────────
    pip install huggingface_hub pyarrow pandas python-dotenv

Run
───
    python phase0_data_prep/scripts/hf_dataset_push.py
"""

import gc
import json
import os
import queue
import threading
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from huggingface_hub import HfApi
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load credentials from .env file
load_dotenv()

# ============================================================================
#   CONFIGURATION — only edit this block
# ============================================================================

HF_TOKEN    = os.getenv("HF_TOKEN")        # huggingface.co/settings/tokens (write)
HF_USERNAME = os.getenv("HF_USERNAME")     # your HuggingFace username
REPO_ID     = f"{HF_USERNAME}/synthetic-realism-study"
PRIVATE     = True   # Keep True — redistribution of third-party datasets is restricted

# Root of your local workspace (where Datasets/ folder lives)
WORKSPACE_ROOT = Path(r"F:\vscode\Synthetic_Realism_Study")

# BTL unified cohorts — N = 7,539 each (from protocol_constants.yaml)
# Prerequisite: run btl_balance_hf_slice.py to produce Datasets/cache/btl/hf_unified_7539/
DATASETS = [
    {
        "name":        "UrbanSyn",
        "btl_level":   "L2",
        "hf_folder":   "data/btl_urbansyn_7539",
        "coco_json":   "Datasets/cache/btl/hf_unified_7539/urbansyn/train_coco.json",
        "paths_txt":   "Datasets/cache/btl/hf_unified_7539/urbansyn/train_image_paths.txt",
    },
    {
        "name":        "Synscapes",
        "btl_level":   "L1",
        "hf_folder":   "data/btl_synscapes_7539",
        "coco_json":   "Datasets/cache/btl/hf_unified_7539/synscapes/train_coco.json",
        "paths_txt":   "Datasets/cache/btl/hf_unified_7539/synscapes/train_image_paths.txt",
    },
    {
        "name":        "RealDriveSim",
        "btl_level":   "L3",
        "hf_folder":   "data/btl_realdrivesim_7539",
        "coco_json":   "Datasets/cache/btl/hf_unified_7539/realdrivesim/train_coco.json",
        "paths_txt":   "Datasets/cache/btl/hf_unified_7539/realdrivesim/train_image_paths.txt",
    },
]

UNIFIED_N        = 7539    # protocol volume cap (protocol_constants.yaml)
CHUNK_SIZE       = 25      # images per Parquet shard (~75 MB); keep small to avoid HF LFS stall
ROW_GROUP_SIZE   = 25
NUM_READ_WORKERS = 8       # parallel image reads per shard

TEMP_DIR      = "./hf_push_temp"
PROGRESS_FILE = "./phase0_data_prep/hf_upload_progress.json"

# Wall-clock deadline per upload attempt; catches stalled-but-alive TCP connections.
UPLOAD_WALL_TIMEOUT  = 720   # seconds
QUEUE_POLL_INTERVAL  = 30    # seconds
INTER_SHARD_DELAY    = 4     # seconds between successful shard uploads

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

def load_coco_annotations(coco_path: Path):
    """
    Returns
    -------
    ann_by_relpath : dict  full relative file_name → list of annotation dicts
                     Keyed by the full file_name string (not just basename) to
                     avoid collisions in datasets like RealDriveSim where many
                     scenes share identical frame filenames.
    categories_json : str  JSON-serialised category list
    scale_normalized : bool  True if btl_scale_normalize.py has been applied
    n_images : int
    """
    print(f"  Loading COCO: {coco_path.name}")
    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    categories      = coco.get("categories", [])
    categories_json = json.dumps(categories)
    info            = coco.get("info", {})
    scale_normalized = "scale_normalization" in info

    image_info = {img["id"]: img for img in coco.get("images", [])}
    ann_by_id  = {}
    for ann in coco.get("annotations", []):
        ann_by_id.setdefault(ann["image_id"], []).append(ann)

    # Key by FULL relative path — basenames collide heavily in RealDriveSim
    # (32k images across hundreds of scenes, only 20 unique timestamps per scene).
    ann_by_relpath = {
        img["file_name"]: ann_by_id.get(img_id, [])
        for img_id, img in image_info.items()
    }

    print(f"    {len(image_info):,} images | "
          f"{len(coco.get('annotations', [])):,} annotations | "
          f"{len(categories)} categories | "
          f"scale_normalized={scale_normalized}")
    return ann_by_relpath, categories_json, scale_normalized, len(image_info)

# ============================================================================
#   PARQUET WRITING
# ============================================================================

def write_shard(rows, output_path):
    df    = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table, output_path,
        row_group_size=ROW_GROUP_SIZE,
        use_dictionary=False,
        compression="snappy",
        write_statistics=True,
        data_page_size=1024 * 1024,
    )
    del df, table
    gc.collect()

# ============================================================================
#   UPLOAD WITH RETRY + WALL-CLOCK DEADLINE
# ============================================================================

def upload_file(api: HfApi, local_path, hf_path, max_retries=6):
    """Upload with retry; each attempt has a hard wall-clock deadline."""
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
                _future.result(timeout=UPLOAD_WALL_TIMEOUT)
                return True
            except TimeoutError:
                print(f"\n    Attempt {attempt}/{max_retries} TIMEOUT ({UPLOAD_WALL_TIMEOUT}s)")
                _future.cancel()
            except Exception as e:
                print(f"\n    Attempt {attempt}/{max_retries} failed: {e}")

        if attempt < max_retries:
            wait = min(60 * attempt, 300)
            print(f"    Retrying in {wait}s...")
            time.sleep(wait)
    return False

# ============================================================================
#   PER-DATASET PUSH
# ============================================================================

def push_dataset(ds_cfg: dict, api: HfApi, progress: dict):
    """Upload one BTL cohort into its HF subfolder.

    Uses a two-thread pipeline (builder + uploader) so shard N+1 is written
    while shard N is in flight. Images within each shard are read in parallel.
    Annotation lookup is keyed by full relative path to prevent collisions.
    """
    name      = ds_cfg["name"]
    level     = ds_cfg["btl_level"]
    hf_folder = ds_cfg["hf_folder"]
    coco_path = WORKSPACE_ROOT / ds_cfg["coco_json"]
    paths_txt = WORKSPACE_ROOT / ds_cfg["paths_txt"]

    print()
    print("=" * 64)
    print(f"  {name} ({level})  ->  {REPO_ID}/{hf_folder}")
    print("=" * 64)

    if not coco_path.is_file():
        print(f"  SKIP — COCO not found: {coco_path}")
        print(f"         Run btl_balance_hf_slice.py first.")
        return
    if not paths_txt.is_file():
        print(f"  SKIP — image paths file not found: {paths_txt}")
        return

    ann_by_relpath, categories_json, scale_normalized, n_coco = \
        load_coco_annotations(coco_path)

    # Upload raw COCO JSON as a reference artifact
    print(f"\n  Uploading COCO annotation file...")
    ok = upload_file(api, str(coco_path), f"{hf_folder}/annotations/train_coco.json")
    print(f"  {'OK' if ok else 'FAILED'}\n")

    with open(paths_txt, encoding="utf-8") as f:
        image_paths = [WORKSPACE_ROOT / line.strip() for line in f if line.strip()]
    print(f"  {len(image_paths):,} images on disk  |  {n_coco:,} in COCO  |  target={UNIFIED_N:,}")
    if len(image_paths) != UNIFIED_N:
        print(f"  WARNING: image count {len(image_paths):,} != UNIFIED_N {UNIFIED_N:,} — "
              f"run btl_balance_hf_slice.py to resample")

    num_shards  = (len(image_paths) + CHUNK_SIZE - 1) // CHUNK_SIZE
    split_key   = name
    resume_from = progress.get(split_key, 0)
    print(f"  {num_shards} shards of {CHUNK_SIZE}  |  resuming from #{resume_from}\n")

    upload_errors  = []
    uploaded_count = 0
    shutdown       = threading.Event()
    build_q        = queue.Queue(maxsize=2)

    def _q_put(item):
        while not shutdown.is_set():
            try:
                build_q.put(item, timeout=QUEUE_POLL_INTERVAL)
                return True
            except queue.Full:
                pass
        return False

    def _resolve_lidar(img_path: Path) -> bytes | None:
        """
        For RealDriveSim only: resolve the corresponding LiDAR .npz from the image path.
        Three source layouts:
          images__normal_weather_sampled/scene_XXXXXX/CS_FRONT/TIMESTAMP.png
          images__adverse_weather_batch_1/rgb/scene_XXXXXX/CS_FRONT/TIMESTAMP.png
          images__adverse_weather_batch_2/rgb/scene_XXXXXX/CS_FRONT/TIMESTAMP.png
        All map to: lidar__<weather>/point_cloud/scene_XXXXXX/HDL_32E/TIMESTAMP.npz
        """
        if name != "RealDriveSim":
            return None
        try:
            parts = img_path.parts
            rds_root = WORKSPACE_ROOT / "Datasets" / "synthetic" / "RealDriveSim"
            for i, p in enumerate(parts):
                if p.startswith("images__"):
                    lidar_folder = p.replace("images__", "lidar__")
                    lidar_base = rds_root / lidar_folder / "point_cloud"
                    # Skip optional 'rgb' intermediate dir present in adverse batches
                    offset = 1 if parts[i + 1] == "rgb" else 0
                    scene_id  = parts[i + 1 + offset]
                    timestamp = Path(parts[i + 3 + offset]).stem
                    lidar_path = lidar_base / scene_id / "HDL_32E" / f"{timestamp}.npz"
                    if lidar_path.is_file():
                        with open(lidar_path, "rb") as fh:
                            return fh.read()
                    break
        except Exception:
            pass
        return None

    def _read_one(img_path: Path):
        try:
            with open(img_path, "rb") as fh:
                return img_path, fh.read(), None
        except Exception as exc:
            return img_path, None, str(exc)

    def builder():
        try:
            for chunk_idx in range(resume_from, num_shards):
                if shutdown.is_set():
                    break

                shard_name  = f"train-{chunk_idx:05d}-of-{num_shards:05d}.parquet"
                hf_path     = f"{hf_folder}/{shard_name}"
                local_path  = os.path.join(TEMP_DIR, f"{name}_{chunk_idx}.parquet")
                chunk_paths = image_paths[chunk_idx * CHUNK_SIZE:(chunk_idx + 1) * CHUNK_SIZE]

                rows = []
                try:
                    with ThreadPoolExecutor(max_workers=NUM_READ_WORKERS) as pool:
                        for img_path, img_bytes, err in (
                            f.result() for f in as_completed(
                                pool.submit(_read_one, p) for p in chunk_paths
                            )
                        ):
                            if err:
                                print(f"\n    Skipping {img_path.name}: {err}")
                                continue

                            # Build full relative path key to match ann_by_relpath
                            # Try both the stored file_name format and the workspace-relative path
                            rel_candidates = [
                                str(img_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                            ]
                            # Also try the path as stored in the COCO file_name field
                            # (which may have a different root prefix — handled by trying both)
                            anns = []
                            for rel in rel_candidates:
                                if rel in ann_by_relpath:
                                    anns = ann_by_relpath[rel]
                                    break
                            # Fallback: match by basename if unambiguous
                            if not anns:
                                matches = [v for k, v in ann_by_relpath.items()
                                           if k.endswith("/" + img_path.name)]
                                if len(matches) == 1:
                                    anns = matches[0]

                            row = {
                                "file_name":        str(img_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                                "image":            {"bytes": img_bytes},
                                "coco_annotations": json.dumps(anns),
                                "categories":       categories_json,
                                "dataset_name":     name,
                                "btl_level":        level,
                                "unified_n":        UNIFIED_N,
                                "scale_normalized": scale_normalized,
                            }
                            lidar_bytes = _resolve_lidar(img_path)
                            if lidar_bytes is not None:
                                row["lidar_point_cloud"] = {"bytes": lidar_bytes}
                            rows.append(row)

                    write_shard(rows, local_path)
                    del rows
                    shard_mb = os.path.getsize(local_path) / 1e6
                    _q_put((chunk_idx, shard_name, hf_path, local_path, shard_mb))
                except Exception as exc:
                    gc.collect()
                    print(f"\n  Build failed for shard {chunk_idx}: {exc}")
                    _q_put((chunk_idx, shard_name, hf_path, None, 0))
        finally:
            build_q.put(None)  # sentinel — always sent

    def uploader():
        nonlocal uploaded_count
        while True:
            item = None
            while item is None and not shutdown.is_set():
                try:
                    item = build_q.get(timeout=QUEUE_POLL_INTERVAL)
                except queue.Empty:
                    if not build_thread.is_alive() and build_q.empty():
                        return

            if item is None:
                break

            chunk_idx, shard_name, hf_path, local_path, shard_mb = item
            print(f"  [{chunk_idx+1:>4}/{num_shards}] {shard_name}  {shard_mb:.0f}MB",
                  end="  ", flush=True)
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

    thread_deadline = num_shards * (UPLOAD_WALL_TIMEOUT + 300) + 600
    build_thread.join(timeout=thread_deadline)
    upload_thread.join(timeout=thread_deadline)

    if build_thread.is_alive() or upload_thread.is_alive():
        print(f"\n  WARNING: threads still alive after {thread_deadline}s — signalling shutdown.")
        shutdown.set()
        build_thread.join(timeout=120)
        upload_thread.join(timeout=120)

    print(f"\n  {name} done — uploaded: {uploaded_count}  "
          f"skipped: {resume_from}  failed: {len(upload_errors)}")
    if upload_errors:
        print(f"  Failed shards (re-run to retry): {upload_errors}")

# ============================================================================
#   DATASET CARD
# ============================================================================

_DATASET_CARD = """\
---
license: other
license_name: third-party-research-only
license_link: LICENSE
tags:
  - object-detection
  - autonomous-driving
  - synthetic-data
  - domain-adaptation
  - btl
size_categories:
  - 10K<n<100K
---

# BTL Synthetic Realism Study — Unified Cohorts (N = 7,539 each)

Three synthetic driving datasets standardised for the **Bridged Transfer Learning++ (BTL++)** protocol.
Each cohort contains exactly **7,539 images** with 3-class unified annotations (Car / Pedestrian / Truck).

| Cohort | Realism Level | Source | Median BBox (px²) | JSD vs L2 |
|--------|--------------|--------|-------------------|-----------|
| Synscapes (L1) | Medium | Synscapes | 2,204 (pre-norm) | 0.085 |
| UrbanSyn (L2) | Functional | UrbanSyn | 2,072 (pre-norm) | REF |
| RealDriveSim (L3) | High | RealDriveSim | 1,809 (pre-norm) | 0.002 |

## Protocol

- **Volume parity**: all cohorts subsampled to N = 7,539 (UrbanSyn native count).
- **Class parity**: Jensen–Shannon Divergence < 0.10 (research-grade threshold).
- **Scale normalisation**: `btl_scale_normalize.py` — upscale + center-crop to shift
  median bbox area to **3,632 px²** target. `scale_normalized` field in each row.
- **FC Reinitialisation**: detection head zeroed before real fine-tuning.
- **Incremental fine-tuning**: 10 % real-data increments (10 → 100 %).

## Parquet schema

| Field | Type | Description |
|---|---|---|
| `file_name` | str | Workspace-relative image path |
| `image` | dict | `{"bytes": <image bytes>}` |
| `coco_annotations` | str | JSON list of COCO annotation dicts |
| `categories` | str | JSON list of COCO category dicts |
| `dataset_name` | str | `UrbanSyn` / `Synscapes` / `RealDriveSim` |
| `btl_level` | str | `L1` / `L2` / `L3` |
| `unified_n` | int | `7539` |
| `scale_normalized` | bool | Whether `btl_scale_normalize.py` was applied |
| `lidar_point_cloud` | dict | `{"bytes": <.npz bytes>}` — RealDriveSim only (HDL-32E) |

## Licensing

UrbanSyn, Synscapes, and RealDriveSim are third-party datasets with redistribution
restrictions. This repository is **private**; access requires collaborator approval.
"""


def push_dataset_card(api: HfApi):
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md",
                                     delete=False, encoding="utf-8") as f:
        f.write(_DATASET_CARD)
        tmp = f.name
    ok = upload_file(api, tmp, "README.md")
    os.remove(tmp)
    print(f"  Dataset card {'OK' if ok else 'FAILED'}")

# ============================================================================
#   MAIN
# ============================================================================

def main():
    if not HF_TOKEN or "YOUR_TOKEN" in str(HF_TOKEN):
        print("ERROR: Set HF_TOKEN in .env")
        return
    if not HF_USERNAME or "YourUsername" in str(HF_USERNAME):
        print("ERROR: Set HF_USERNAME in .env")
        return

    os.makedirs(TEMP_DIR, exist_ok=True)
    api      = HfApi(token=HF_TOKEN)
    progress = load_progress()

    try:
        api.create_repo(repo_id=REPO_ID, repo_type="dataset",
                        private=PRIVATE, exist_ok=True)
        vis = "private" if PRIVATE else "public"
        print(f"Repo ready ({vis}): https://huggingface.co/datasets/{REPO_ID}")
    except Exception as e:
        print(f"Could not create/access repo: {e}")
        return

    print("\nPushing dataset card...")
    push_dataset_card(api)

    for ds_cfg in DATASETS:
        push_dataset(ds_cfg, api, progress)

    print(f"\n{'=' * 64}")
    print("All BTL cohorts pushed.")
    print(f"  https://huggingface.co/datasets/{REPO_ID}")
    print(f"  Add collaborators: https://huggingface.co/{REPO_ID}/settings")
    print(f"  Download: snapshot_download('{REPO_ID}', repo_type='dataset')")
    print("=" * 64)


if __name__ == "__main__":
    main()
