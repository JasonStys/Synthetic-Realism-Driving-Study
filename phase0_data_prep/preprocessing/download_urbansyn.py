#!/usr/bin/env python3
"""
download_urbansyn.py
────────────────────
Download UrbanSyn RGB images and 2D bbox JSON from Hugging Face.

Dataset: https://huggingface.co/datasets/UrbanSyn/UrbanSyn
Paper: https://arxiv.org/abs/2312.12176

RGB folder: ~21.5 GB PNG (2048×1024). bbox2d: JSON per image for dynamic objects.

Usage:
    python download_urbansyn.py
    python download_urbansyn.py --rgb-only          # images only (no class stats)

Requires: pip install huggingface_hub python-dotenv

Auth (recommended — fewer 429 rate limits): create `Synthetic_Realism_Study/.env` with:
  HF_TOKEN=hf_xxxxxxxx
Same variable as `hf_dataset_push.py`. See https://huggingface.co/settings/tokens
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Project root = repo root (two levels up from this script)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass
DEFAULT_OUT = PROJECT_ROOT / "Datasets" / "synthetic" / "UrbanSyn"

REPO_ID = "UrbanSyn/UrbanSyn"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UrbanSyn rgb (+ bbox2d) from Hugging Face.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="Download only rgb/ (skip bbox2d annotations).",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("ERROR: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # README uses bbox2D; repo tree often shows bbox2d — include both patterns
    # RGB: rgb/rgb_0001.png …  BBox JSON: bbox2d/bbox2d_0001.json (same index)
    if args.rgb_only:
        allow_patterns = ["rgb/*"]
    else:
        allow_patterns = ["rgb/*", "bbox2d/*"]

    print(f"Repo: {REPO_ID}")
    print(f"Destination: {out}")
    print(f"Patterns: {allow_patterns}")
    print("Downloading (this may take a long time for full rgb)...")

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        print("Using HF_TOKEN from environment (higher rate limits).")
    else:
        print("No HF_TOKEN — anonymous download (may hit HTTP 429). Add HF_TOKEN to .env")

    kwargs = dict(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=allow_patterns,
        token=token,
    )
    # Lower concurrency reduces burst 429s; increase if stable with token
    kwargs["max_workers"] = 4

    path = snapshot_download(**kwargs)
    print(f"\nDone. Snapshot at: {path}")
    print(f"RGB images: {out / 'rgb'}")
    if not args.rgb_only:
        for sub in ("bbox2d",):
            p = out / sub
            if p.exists():
                print(f"BBox JSON: {p}")


if __name__ == "__main__":
    main()
