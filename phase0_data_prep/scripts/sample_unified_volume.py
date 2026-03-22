#!/usr/bin/env python3
"""
Randomly sample Synscapes or RealDriveSim image lists to match UrbanSyn volume (7539).

Does not download data — points at existing `Datasets/` trees and writes a manifest CSV
+ optional file copies.

Usage (repo root):
  python phase0_data_prep/scripts/sample_unified_volume.py synscapes \\
      --images-dir Datasets/synthetic/Synscapes/images \\
      --out-dir Datasets/synthetic/Synscapes/sampled_7539 \\
      --seed 42

  python phase0_data_prep/scripts/sample_unified_volume.py realdrivesim \\
      --images-dir path/to/images \\
      --out-dir Datasets/synthetic/RealDriveSim/sampled_7539
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

# Default cap — must match phase1_model_training/configs/protocol_constants.yaml
DEFAULT_N = 7539

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    out: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            out.append(p)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample dataset to unified BTL volume (7539).")
    ap.add_argument(
        "dataset",
        choices=("synscapes", "realdrivesim"),
        help="Which synthetic set to subsample",
    )
    ap.add_argument("--images-dir", type=Path, required=True, help="Root folder of images")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir for manifest (and copies if --copy)")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help=f"Target count (default {DEFAULT_N})")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--copy",
        action="store_true",
        help="Copy selected images into out-dir/images (otherwise manifest only)",
    )
    args = ap.parse_args()

    root = args.images_dir.resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    all_imgs = list_images(root)
    if len(all_imgs) < args.n:
        raise SystemExit(
            f"Need at least {args.n} images, found {len(all_imgs)} under {root}"
        )

    rng = random.Random(args.seed)
    chosen = rng.sample(all_imgs, args.n)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / f"manifest_{args.dataset}_n{args.n}_seed{args.seed}.csv"

    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "abs_path"])
        for p in chosen:
            try:
                rel = p.relative_to(root)
            except ValueError:
                rel = p.name
            w.writerow([str(rel), str(p)])

    if args.copy:
        img_out = out_dir / "images"
        img_out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(chosen):
            dst = img_out / f"{i:05d}_{p.name}"
            shutil.copy2(p, dst)

    print(f"Wrote {len(chosen)} paths to {manifest}")
    if args.copy:
        print(f"Copied images to {img_out}")


if __name__ == "__main__":
    main()
