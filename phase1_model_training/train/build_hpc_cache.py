import os
import urllib.request
import zipfile
import shutil

cache_dir: str = "pytorch_hpc_cache/hub"
checkpoints_dir: str = os.path.join(cache_dir, "checkpoints")
dino_dir: str = os.path.join(cache_dir, "facebookresearch_dino_main")

os.makedirs(checkpoints_dir, exist_ok=True)

urls: dict[str, str] = {
    "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth": "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
    "dino_vits16_pretrain.pth": "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth",
    "main.zip": "https://github.com/facebookresearch/dino/archive/refs/heads/main.zip",
}

for filename, url in urls.items():
    dest = os.path.join(checkpoints_dir if filename.endswith(".pth") else cache_dir, filename)
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, dest)

print("Extracting DINO repository...")
with zipfile.ZipFile(os.path.join(cache_dir, "main.zip"), "r") as z:
    z.extractall(cache_dir)

# Rename dino-main to facebookresearch_dino_main to match torch.hub signature
extracted_dir = os.path.join(cache_dir, "dino-main")
if os.path.exists(extracted_dir):
    if os.path.exists(dino_dir):
        shutil.rmtree(dino_dir)
    os.rename(extracted_dir, dino_dir)

os.remove(os.path.join(cache_dir, "main.zip"))

print("Zipping up cache...")
shutil.make_archive("pytorch_hpc_cache", "zip", "pytorch_hpc_cache")
shutil.rmtree("pytorch_hpc_cache")

print("DONE! Created pytorch_hpc_cache.zip")
