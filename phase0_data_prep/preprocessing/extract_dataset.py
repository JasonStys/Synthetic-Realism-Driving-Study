#!/usr/bin/env python3
"""
extract_dataset.py
------------------
Extract the SceneFlow Driving dataset archives downloaded by download_dataset.py.

Usage:
    python extract_dataset.py /path/to/DrivIng_zipped /path/to/DrivIng
    python extract_dataset.py /path/to/DrivIng_zipped /path/to/DrivIng --delete-chunks
    python extract_dataset.py /path/to/DrivIng_zipped /path/to/DrivIng --delete-tar
    python extract_dataset.py /path/to/DrivIng_zipped /path/to/DrivIng --delete-chunks --delete-tar

Arguments:
    zip_dir     Directory containing the downloaded .tar (or .tar.aa/.tar.ab…)
                archives produced by download_dataset.py.
    out_dir     Destination directory for the extracted dataset.

Flags:
    --delete-chunks     Remove the multi-part chunk files (.tar.aa, .tar.ab …)
                        after they have been merged into a single .tar.
    --delete-tar        Remove the merged .tar files after extraction.

Expected input archives (any subset is fine):
    driving__frames_finalpass.tar       images, final rendering pass
    driving__frames_cleanpass.tar       images, clean rendering pass
    driving__disparity.tar              .pfm disparity maps
    driving__optical_flow_flo.tar       .flo optical flow
    driving__camera_data.tar            camera calibration XML files

Output directory layout after extraction:
    <out_dir>/
        frames_finalpass/
            15mm_focallength/
                scene_backwards/{fast,slow}/left|right/  *.png
            35mm_focallength/ ...
        frames_cleanpass/ ...
        disparity/
            15mm_focallength/
                scene_backwards/{fast,slow}/left|right/  *.pfm
        optical_flow/ ...
        camera_data/
            15mm_focallength/ ...  camera_data.xml
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_chunks(zip_dir: Path, base_name: str) -> list[Path]:
    """Return sorted list of .tar.aa / .tar.ab … chunks for *base_name*."""
    pattern = re.compile(
        r"^" + re.escape(base_name) + r"\.tar\.[a-z]{2}$"
    )
    chunks = sorted(
        p for p in zip_dir.iterdir() if pattern.match(p.name)
    )
    return chunks


def _sizeof_fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def _merge_chunks(chunks: list[Path], merged: Path) -> None:
    """Concatenate chunk files into *merged* if it does not already exist."""
    if merged.exists():
        print(f"  [SKIP merge] {merged.name} already exists.")
        return

    total = sum(p.stat().st_size for p in chunks)
    print(
        f"  Merging {len(chunks)} chunks → {merged.name} "
        f"({_sizeof_fmt(total)})"
    )
    chunk_size = 1 << 20  # 1 MB
    written = 0
    with (
        open(merged, "wb") as out_fh,
        tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
             desc=merged.name[:40], ncols=90) as pbar,
    ):
        for chunk_path in chunks:
            with open(chunk_path, "rb") as in_fh:
                while True:
                    data = in_fh.read(chunk_size)
                    if not data:
                        break
                    out_fh.write(data)
                    pbar.update(len(data))
                    written += len(data)


def _extract_tar(tar_path: Path, out_dir: Path) -> None:
    """Extract *tar_path* into *out_dir* with a progress bar."""
    print(f"  Extracting {tar_path.name} → {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(tar_path, "r:*") as tf:
            members = tf.getmembers()
            total = sum(m.size for m in members if m.isfile())
            with tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=tar_path.name[:40],
                ncols=90,
            ) as pbar:
                for member in members:
                    tf.extract(member, path=out_dir, filter="data")
                    if member.isfile():
                        pbar.update(member.size)
    except tarfile.TarError as exc:
        # Fall back to system tar (handles large files better on Windows with WSL)
        print(f"  [WARN] Python tarfile failed: {exc}")
        print(f"  Falling back to system tar…")
        _extract_tar_system(tar_path, out_dir)


def _extract_tar_system(tar_path: Path, out_dir: Path) -> None:
    """Extract using the system `tar` command."""
    result = subprocess.run(
        ["tar", "-xf", str(tar_path), "-C", str(out_dir)],
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"  [ERROR] system tar failed for {tar_path.name}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Known archive stems → whether they exist as chunks or single files
# ---------------------------------------------------------------------------
_ARCHIVE_STEMS = [
    "driving__frames_finalpass",
    "driving__frames_cleanpass",
    "driving__disparity",
    "driving__optical_flow_flo",
    "driving__camera_data",
]


def extract(
    zip_dir: Path,
    out_dir: Path,
    delete_chunks: bool,
    delete_tar: bool,
) -> None:
    if not zip_dir.exists():
        sys.exit(f"[ERROR] zip_dir does not exist: {zip_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Source      : {zip_dir}")
    print(f"Destination : {out_dir}")
    print()

    processed = 0

    for stem in _ARCHIVE_STEMS:
        single = zip_dir / f"{stem}.tar"
        chunks = _find_chunks(zip_dir, stem)

        if not single.exists() and not chunks:
            # Not downloaded – skip silently (user may have downloaded subset)
            continue

        processed += 1
        print(f"[{processed}] {stem}")

        # ---- Step 1: merge chunks if needed ----------------------------
        if chunks and not single.exists():
            _merge_chunks(chunks, single)

        # ---- Step 2: extract -------------------------------------------
        if single.exists():
            _extract_tar(single, out_dir)
        else:
            print(f"  [WARN] could not find or create {single.name} – skipped.")
            continue

        # ---- Step 3: optional cleanup ----------------------------------
        if delete_chunks and chunks:
            for c in chunks:
                c.unlink()
                print(f"  deleted chunk: {c.name}")

        if delete_tar and single.exists():
            single.unlink()
            print(f"  deleted tar: {single.name}")

        print()

    if processed == 0:
        print(
            "[WARN] No archives found in the source directory.\n"
            f"  Expected files like 'driving__frames_finalpass.tar' in:\n"
            f"  {zip_dir}"
        )
        sys.exit(1)

    print("Extraction complete.")
    print(f"Dataset is ready at: {out_dir}")
    print()
    print("Next step – test 3D bounding boxes on a random image:")
    print(f"  python test_3d_bbox_driving.py {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract SceneFlow Driving dataset archives.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "zip_dir",
        help="Directory containing downloaded .tar / .tar.aa … archives.",
    )
    p.add_argument(
        "out_dir",
        help="Destination directory for the extracted dataset.",
    )
    p.add_argument(
        "--delete-chunks",
        action="store_true",
        help="Delete .tar.aa/.tar.ab … chunk files after merging.",
    )
    p.add_argument(
        "--delete-tar",
        action="store_true",
        help="Delete merged .tar files after extraction.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract(
        zip_dir=Path(args.zip_dir),
        out_dir=Path(args.out_dir),
        delete_chunks=args.delete_chunks,
        delete_tar=args.delete_tar,
    )
