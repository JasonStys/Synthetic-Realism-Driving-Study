"""download_coco_filtered.py

Downloads COCO 2017 train + val images, keeping only images that contain
at least one annotation of the focus classes:

    person  (COCO cat id 1)  →  maps to "pedestrian" in our evaluation
    car     (COCO cat id 3)
    truck   (COCO cat id 8)

Images are downloaded individually per URL after filtering the annotations,
so only relevant images are fetched (no 18 GB full-zip required).

Output layout:
    Datasets/COCO/
        annotations/
            instances_train2017.json
            instances_val2017.json
        train2017/          ← filtered training images (~50–70k)
        val2017/            ← filtered validation images (~3–4k)

Usage:
    python download_coco_filtered.py

To skip training images (val only):
    python download_coco_filtered.py --val-only
"""

import argparse
import json
import shutil
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen, urlretrieve


# ── Configuration ──────────────────────────────────────────────────────────────
COCO_DIR  = Path("Datasets/COCO")
ANN_DIR   = COCO_DIR / "annotations"
VAL_DIR   = COCO_DIR / "val2017"
TRAIN_DIR = COCO_DIR / "train2017"

TARGET_CATEGORIES = {1: "person", 3: "car", 8: "truck"}

ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
VAL_BASE_URL   = "http://images.cocodataset.org/val2017/"
TRAIN_BASE_URL = "http://images.cocodataset.org/train2017/"

# Parallel download workers — increase if you have fast bandwidth
MAX_WORKERS = 24


# ── Download helpers ───────────────────────────────────────────────────────────
def _reporthook(count, block_size, total_size):
    if total_size > 0:
        pct = min(100, count * block_size * 100 // total_size)
        done = count * block_size / 1e6
        total = total_size / 1e6
        print(f"\r    {pct:3d}%  {done:.0f} / {total:.0f} MB", end="", flush=True)


def download_file(url: str, dest: Path, label: str = "") -> None:
    """Download `url` to `dest` with a simple progress indicator."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"  Downloading {label or dest.name} …", flush=True)
    try:
        urlretrieve(url, tmp, _reporthook)
        print()
        tmp.rename(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def download_one_image(args: tuple) -> tuple[str, bool, str | None]:
    """Worker: download a single COCO image. Returns (filename, ok, error)."""
    base_url, dest_dir, filename = args
    dest = dest_dir / filename
    if dest.exists():
        return filename, True, None
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with urlopen(base_url + filename, timeout=30) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.rename(dest)
        return filename, True, None
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return filename, False, str(exc)


def download_images_parallel(
    base_url: str,
    dest_dir: Path,
    filenames: list[str],
    label: str,
    max_workers: int = MAX_WORKERS,
) -> int:
    """Download images in parallel with live progress. Returns success count."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in filenames if not (dest_dir / f).exists()]
    already = len(filenames) - len(todo)
    if already:
        print(f"    {already:,} already on disk, {len(todo):,} to download")
    if not todo:
        print(f"  {label}: all {len(filenames):,} images already present.")
        return len(filenames)

    print(f"  Downloading {len(todo):,} {label} images ({max_workers} workers) …", flush=True)

    lock     = threading.Lock()
    counter  = [0]
    success  = [0]
    failures = []

    args_list = [(base_url, dest_dir, fn) for fn in todo]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(download_one_image, a): a[2] for a in args_list}
        for fut in as_completed(futures):
            fn, ok, err = fut.result()
            with lock:
                counter[0] += 1
                if ok:
                    success[0] += 1
                else:
                    failures.append((fn, err))
                n, tot = counter[0], len(todo)
                if n % 250 == 0 or n == tot:
                    pct = n * 100 // tot
                    print(
                        f"\r    {n:>6,}/{tot:,}  ({pct:3d}%)  "
                        f"{success[0]:,} ok  {len(failures)} failed",
                        end="",
                        flush=True,
                    )
    print()

    if failures:
        print(f"\n  WARNING: {len(failures)} download(s) failed:")
        for fn, err in failures[:10]:
            print(f"    {fn}: {err}")
        if len(failures) > 10:
            print(f"    … and {len(failures) - 10} more")

    return success[0]


# ── Annotation helpers ─────────────────────────────────────────────────────────
def extract_annotations(zip_path: Path) -> None:
    """Extract only instances_*.json files from the annotations zip."""
    print("  Extracting annotation files …")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.startswith("annotations/instances_")]
        if not members:
            # fallback: extract everything that looks like an instances file
            members = [m for m in zf.namelist() if "instances_" in m]
        for member in sorted(members):
            # normalise path separators on Windows
            out_path = COCO_DIR / Path(member)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"    Extracted: {out_path.relative_to(COCO_DIR)}")
    zip_path.unlink(missing_ok=True)


def filter_by_categories(ann_json: Path, cat_ids: set[int]) -> list[str]:
    """Return sorted list of image file_names that have a target-class annotation."""
    print(f"  Parsing {ann_json.name} …", flush=True)
    with open(ann_json, encoding="utf-8") as f:
        data = json.load(f)

    id_to_filename: dict[int, str] = {img["id"]: img["file_name"] for img in data["images"]}
    matched_ids: set[int] = set()
    for ann in data["annotations"]:
        if ann["category_id"] in cat_ids:
            matched_ids.add(ann["image_id"])

    total = len(data["images"])
    kept  = len(matched_ids)
    cat_names = ", ".join(v for k, v in sorted(TARGET_CATEGORIES.items()) if k in cat_ids)
    print(f"    {kept:,} / {total:,} images contain [{cat_names}]")

    # Class breakdown
    class_counts: dict[int, set[int]] = {c: set() for c in cat_ids}
    for ann in data["annotations"]:
        if ann["category_id"] in cat_ids:
            class_counts[ann["category_id"]].add(ann["image_id"])
    for cat_id, img_set in sorted(class_counts.items()):
        print(f"      {TARGET_CATEGORIES[cat_id]:10s}: {len(img_set):,} images")

    return sorted(id_to_filename[iid] for iid in matched_ids if iid in id_to_filename)


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Download filtered COCO 2017 images")
    parser.add_argument(
        "--val-only", action="store_true",
        help="Skip training images (downloads validation set only)"
    )
    parser.add_argument(
        "--workers", type=int, default=MAX_WORKERS,
        help=f"Parallel download workers (default {MAX_WORKERS})"
    )
    args = parser.parse_args()
    workers = args.workers

    cat_ids = set(TARGET_CATEGORIES.keys())

    print("=" * 68)
    print("  COCO 2017 Filtered Download")
    print(f"  Target classes : {', '.join(f'{v} (id={k})' for k, v in sorted(TARGET_CATEGORIES.items()))}")
    print(f"  Output directory: {COCO_DIR.resolve()}")
    print("=" * 68)

    # ── Step 1: Annotations ───────────────────────────────────────────────────
    train_ann = ANN_DIR / "instances_train2017.json"
    val_ann   = ANN_DIR / "instances_val2017.json"

    if not train_ann.exists() or not val_ann.exists():
        COCO_DIR.mkdir(parents=True, exist_ok=True)
        ann_zip = COCO_DIR / "annotations_trainval2017.zip"
        if not ann_zip.exists():
            download_file(ANNOTATIONS_URL, ann_zip, "annotations_trainval2017.zip (~241 MB)")
        extract_annotations(ann_zip)
    else:
        print("  Annotations already extracted — skipping download.")

    # ── Step 2: Filter ────────────────────────────────────────────────────────
    print()
    print("─" * 68)
    print("  Filtering val2017 …")
    val_filenames = filter_by_categories(val_ann, cat_ids)

    if not args.val_only:
        print()
        print("  Filtering train2017 …")
        train_filenames = filter_by_categories(train_ann, cat_ids)
    else:
        train_filenames = []
        print()
        print("  Skipping train (--val-only specified).")

    # ── Step 3: Download images ───────────────────────────────────────────────
    print()
    print("─" * 68)
    print("  Downloading val2017 …")
    download_images_parallel(VAL_BASE_URL,   VAL_DIR,   val_filenames,   "val2017",   workers)

    if train_filenames:
        print()
        print("─" * 68)
        print("  Downloading train2017 …")
        print(f"  Note: ~{len(train_filenames):,} images × ~150 KB ≈ {len(train_filenames)*150//1024:,} MB")
        print("  This may take a while. Ctrl-C is safe — re-run to resume.")
        download_images_parallel(TRAIN_BASE_URL, TRAIN_DIR, train_filenames, "train2017", workers)

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 68)
    print("  DONE")
    n_val   = sum(1 for _ in VAL_DIR.glob("*.jpg"))   if VAL_DIR.exists()   else 0
    n_train = sum(1 for _ in TRAIN_DIR.glob("*.jpg")) if TRAIN_DIR.exists() else 0
    print(f"  val2017  : {n_val:>7,} images  →  {VAL_DIR}")
    if not args.val_only:
        print(f"  train2017: {n_train:>7,} images  →  {TRAIN_DIR}")
    print()
    print("  Notebook config — these paths will be auto-detected:")
    print(f"    COCO_PATH       = Path(\"{VAL_DIR}\")")
    if not args.val_only:
        print(f"    COCO_TRAIN_PATH = Path(\"{TRAIN_DIR}\")")
    print("=" * 68)


if __name__ == "__main__":
    main()
