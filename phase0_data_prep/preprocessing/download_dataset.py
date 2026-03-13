    #!/usr/bin/env python3
"""
download_dataset.py
-------------------
Download the SceneFlow **Driving** dataset from Freiburg.

Usage:
    conda activate driving_dataset_scripts
    python download_dataset.py /path/to/DrivIng_zipped
    python download_dataset.py /path/to/DrivIng_zipped --full

Flags:
    --full          download everything: images (clean+final pass), disparity,
                    optical flow and camera data  (default: images + disparity
                    + camera data only)
    --pass          which image pass to download: 'clean', 'final', or 'both'
                    (default: final)
    --cookies FILE  path to a Netscape-format cookies.txt from the Freiburg
                    download session (needed if direct links require login)
    --workers N     parallel download workers (default: 4)
    --resume        skip files that already exist on disk

Dataset home:
    https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html

File structure produced in <out_dir>:
    <out_dir>/
        driving__frames_finalpass.tar       (~22 GB)
        driving__frames_cleanpass.tar       (~22 GB, only with --pass both/clean)
        driving__disparity.tar              (~26 GB)
        driving__optical_flow_flo.tar       (~100 GB, only with --full)
        driving__camera_data.tar            (~1 MB)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Canonical download URLs.  Freiburg hosts files under this base.  If the
# file has been split into chunks the pattern is <name>.tar.aa, .tar.ab, etc.
# The list of parts is auto-detected by probing incrementally.
# ---------------------------------------------------------------------------
_BASE = (
    "https://lmb.informatik.uni-freiburg.de"
    "/data/SceneFlowDatasets_CVPR16/Release_april16/data/Driving/"
)

# (local_filename, url_path, required_for_full_only)
_FILES: list[tuple[str, str, bool]] = [
    # images
    (
        "driving__frames_finalpass.tar",
        "raw_data/driving__frames_finalpass.tar",
        False,
    ),
    (
        "driving__frames_cleanpass.tar",
        "raw_data/driving__frames_cleanpass.tar",
        False,  # gated by --pass flag, not --full
    ),
    # disparity
    (
        "driving__disparity.tar",
        "derived_data/driving__disparity.tar",
        False,
    ),
    # optical flow (very large – full only)
    (
        "driving__optical_flow_flo.tar",
        "derived_data/driving__optical_flow_flo_format.tar",
        True,
    ),
    # camera data
    (
        "driving__camera_data.tar",
        "raw_data/driving__camera_data.tar",
        False,
    ),
]

_CHUNK_SUFFIXES = [
    chr(ord("a") + i) + chr(ord("a") + j)
    for i in range(26)
    for j in range(26)
]  # aa, ab, ac, ... up to zz


def _build_session(cookies_path: Optional[str]) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (compatible; SceneFlow-Downloader/1.0; "
                "+https://lmb.informatik.uni-freiburg.de)"
            ),
            "Referer": (
                "https://lmb.informatik.uni-freiburg.de"
                "/resources/datasets/SceneFlowDatasets.en.html"
            ),
        }
    )
    if cookies_path:
        cookies_path = Path(cookies_path)
        if not cookies_path.exists():
            sys.exit(f"[ERROR] cookies file not found: {cookies_path}")
        # Parse Netscape cookie format
        with open(cookies_path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 7:
                    session.cookies.set(parts[5], parts[6], domain=parts[0])
    return session


def _probe_chunks(session: requests.Session, base_url: str) -> list[str]:
    """Return list of chunk URLs if the file is split, else [base_url]."""
    first_chunk = base_url + ".aa"
    try:
        r = session.head(first_chunk, timeout=10, allow_redirects=True)
        if r.status_code == 200:
            chunks = []
            for suffix in _CHUNK_SUFFIXES:
                url = base_url + f".{suffix}"
                r2 = session.head(url, timeout=10, allow_redirects=True)
                if r2.status_code == 200:
                    chunks.append(url)
                else:
                    break
            return chunks
    except requests.RequestException:
        pass
    return [base_url]


def _sizeof_fmt(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


def _download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    resume: bool,
) -> bool:
    """Download a single URL to dest with optional resume, progress bar.
    Returns True on success, False on HTTP error."""
    headers: dict[str, str] = {}
    mode = "wb"
    start = 0

    if resume and dest.exists():
        start = dest.stat().st_size
        headers["Range"] = f"bytes={start}-"
        mode = "ab"

    try:
        r = session.get(url, headers=headers, stream=True, timeout=60)
    except requests.ConnectionError as exc:
        print(f"  [WARN] connection error for {url}: {exc}")
        return False

    if r.status_code == 416:  # range not satisfiable → already complete
        print(f"  [SKIP] {dest.name} already complete.")
        return True
    if r.status_code == 404:
        print(f"  [WARN] 404 – file not found at:\n    {url}")
        print(
            "  Please download manually from:\n"
            "  https://lmb.informatik.uni-freiburg.de"
            "/resources/datasets/SceneFlowDatasets.en.html\n"
            "  Select 'Driving', add files to your basket, and place the\n"
            f"  downloaded archives in: {dest.parent}"
        )
        return False
    if r.status_code not in (200, 206):
        print(f"  [WARN] HTTP {r.status_code} for {url}")
        return False

    total = int(r.headers.get("content-length", 0)) + start
    desc = dest.name if len(dest.name) <= 40 else dest.name[:37] + "..."
    with (
        open(dest, mode) as fh,
        tqdm(
            total=total,
            initial=start,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
            ncols=90,
        ) as pbar,
    ):
        for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB
            fh.write(chunk)
            pbar.update(len(chunk))
    return True


def download(
    out_dir: Path,
    full: bool,
    img_pass: str,
    cookies_path: Optional[str],
    workers: int,
    resume: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = _build_session(cookies_path)

    # Determine which files to fetch
    targets: list[tuple[str, str]] = []
    for fname, url_path, full_only in _FILES:
        if full_only and not full:
            continue
        if "cleanpass" in fname and img_pass not in ("clean", "both"):
            continue
        if "finalpass" in fname and img_pass not in ("final", "both"):
            continue
        targets.append((fname, urljoin(_BASE, url_path)))

    print(f"Destination  : {out_dir}")
    print(f"Files planned: {len(targets)}")
    print(f"Mode         : {'FULL' if full else 'minimal (images + disparity + calib)'}")
    print()

    for fname, url in targets:
        dest = out_dir / fname
        if resume and dest.exists() and dest.stat().st_size > 0:
            print(f"[RESUME] checking {fname}…")

        # Check if file is split into chunks
        chunk_urls = _probe_chunks(session, url)

        if len(chunk_urls) > 1:
            print(f"[INFO] {fname} is split into {len(chunk_urls)} chunks.")
            ok = True
            for cu in chunk_urls:
                chunk_dest = out_dir / Path(cu).name
                ok = _download_file(session, cu, chunk_dest, resume) and ok
            if not ok:
                print(f"[FAIL] One or more chunks of {fname} failed.")
        else:
            ok = _download_file(session, url, dest, resume)
            if not ok:
                pass  # warning already printed

    print("\nDownload complete.  Next step:")
    print(f"  python extract_dataset.py {out_dir} /path/to/DrivIng "
          "[--delete-chunks] [--delete-tar]")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download the SceneFlow Driving dataset from Freiburg.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "out_dir",
        help="Directory where downloaded archives will be saved.",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Also download optical flow (~100 GB extra).",
    )
    p.add_argument(
        "--pass",
        dest="img_pass",
        choices=["clean", "final", "both"],
        default="final",
        help="Which image rendering pass to download (default: final).",
    )
    p.add_argument(
        "--cookies",
        metavar="FILE",
        help="Netscape cookies.txt from the Freiburg download session.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Download concurrency (default: 4, currently sequential).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-downloaded files / resume partial downloads.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download(
        out_dir=Path(args.out_dir),
        full=args.full,
        img_pass=args.img_pass,
        cookies_path=args.cookies,
        workers=args.workers,
        resume=args.resume,
    )
