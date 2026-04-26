import os
import tarfile
import json
from pathlib import Path

def inspect_tar_shards(base_dir: str):
    base = Path(base_dir)
    print(f"Searching for shards in: {base}")
    
    levels = ["synscapes", "urbansyn", "realdrivesim"]
    for level in levels:
        level_path = base / "cache" / "btl" / "phase0_final" / level
        if not level_path.exists():
            print(f"Level {level} not found at {level_path}")
            continue
            
        tars = sorted(list(level_path.rglob("*.tar")))
        if not tars:
            print(f"No .tar files found for {level}")
            continue
            
        print(f"\n--- Level {level} (First Shard: {tars[0].name}) ---")
        try:
            with tarfile.open(tars[0], "r") as tar:
                # Find the first ann.json
                ann_member = next((m for m in tar.getmembers() if m.name.endswith(".ann.json")), None)
                if not ann_member:
                    print(f"Error: No .ann.json found in {tars[0].name}")
                    continue
                
                f = tar.extractfile(ann_member)
                ann = json.loads(f.read())
                
                # Report IDs
                categories = ann.get("categories", [])
                print("Taxonomy in Categories field:")
                for c in categories:
                    print(f"  ID: {c.get('id')} -> {c.get('name')}")
                
                # Check actual annotation occurrences
                print("Observed IDs in first 100 annotations:")
                observed = set()
                for a in ann.get("annotations", [])[:100]:
                    observed.add(a.get("category_id"))
                print(f"  IDs: {observed}")
                
        except Exception as e:
            print(f"Error reading shard {tars[0].name}: {e}")

if __name__ == "__main__":
    # Default path provided by user in previous turns
    DATA_ROOT = "/data/users/peter337/Datasets"
    inspect_tar_shards(DATA_ROOT)
