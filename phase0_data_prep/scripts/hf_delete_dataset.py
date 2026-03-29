# -*- coding: utf-8 -*-
"""
Delete all files in the Hugging Face dataset repo used by hf_dataset_push.py,
or delete the entire dataset repository.

Requires the same .env as upload:
    HF_TOKEN      (write scope)
    HF_USERNAME

Usage
-----
    # Remove every file in the repo (repo shell remains; empty or minimal)
    python phase0_data_prep/scripts/hf_delete_dataset.py

    # Remove the dataset repository entirely (irreversible; frees the name after delay)
    python phase0_data_prep/scripts/hf_delete_dataset.py --delete-repo

Safety: refuses to run unless you pass --yes on the command line.
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from huggingface_hub import HfApi, delete_repo

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")
REPO_ID = f"{HF_USERNAME}/synthetic-realism-study"

BATCH = 80  # paths per commit (Hub has practical limits on huge commits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wipe Hugging Face dataset repo contents.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Required confirmation — destructive operation.",
    )
    parser.add_argument(
        "--delete-repo",
        action="store_true",
        help="Delete the entire dataset repository (not just files).",
    )
    args = parser.parse_args()

    if not args.yes:
        print("Refusing: pass --yes to confirm you want to delete Hugging Face content.")
        sys.exit(1)

    if not HF_TOKEN or "YOUR_TOKEN" in str(HF_TOKEN):
        print("ERROR: Set HF_TOKEN in .env")
        sys.exit(1)
    if not HF_USERNAME or "YourUsername" in str(HF_USERNAME):
        print("ERROR: Set HF_USERNAME in .env")
        sys.exit(1)

    api = HfApi(token=HF_TOKEN)

    if args.delete_repo:
        print(f"Deleting dataset repository: {REPO_ID}")
        delete_repo(repo_id=REPO_ID, repo_type="dataset", token=HF_TOKEN)
        print("Done — repository removed.")
        return

    try:
        paths = api.list_repo_files(REPO_ID, repo_type="dataset")
    except Exception as e:
        print(f"ERROR listing repo (does it exist?): {e}")
        sys.exit(1)

    if not paths:
        print(f"No files in {REPO_ID} — nothing to delete.")
        return

    print(f"Deleting {len(paths)} file(s) from datasets/{REPO_ID} ...")
    for i in range(0, len(paths), BATCH):
        chunk = paths[i : i + BATCH]
        api.delete_files(
            REPO_ID,
            chunk,
            repo_type="dataset",
            token=HF_TOKEN,
            commit_message=f"Remove batch {i // BATCH + 1} ({len(chunk)} files)",
        )
        print(f"  removed {min(i + len(chunk), len(paths))}/{len(paths)}")

    # Hub may keep .gitattributes; list_repo_files sometimes omits it — force-remove if present
    remaining = api.list_repo_files(REPO_ID, repo_type="dataset")
    for extra in (".gitattributes",):
        if extra in remaining:
            api.delete_file(extra, repo_id=REPO_ID, repo_type="dataset", token=HF_TOKEN)

    print("Done: all files removed from the dataset repo.")


if __name__ == "__main__":
    main()
