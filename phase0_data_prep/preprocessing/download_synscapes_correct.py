#!/usr/bin/env python3
"""
Download all 41 Synscapes .tar.gz chunks from https://synscapes.on.liu.se/synscapes/
Files are: synscapes.tar.gz.00 through synscapes.tar.gz.40 (41 files total, ~4.7 GB each)
Retries failed chunks with exponential backoff — never gives up on a DNS blip.
"""
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pathlib import Path

BASE_URL = "https://synscapes.on.liu.se/synscapes/"
OUTPUT_DIR = Path("Datasets/Synscapes")
NUM_CHUNKS = 41
EXPECTED_SIZE = 4.60 * 1024**3   # ~4.6 GB — chunks smaller than this are re-downloaded
MAX_ATTEMPTS = 20                  # retries per chunk before giving up
CHUNK_SIZE = 4 * 1024 * 1024      # 4 MB read buffer

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=10,
        backoff_factor=2,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_chunk(session: requests.Session, url: str, output_path: Path) -> bool:
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")
    try:
        print(f"  GET {url}")
        response = session.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for data in response.iter_content(chunk_size=CHUNK_SIZE):
                if data:
                    f.write(data)
                    downloaded += len(data)
                    mb = downloaded / 1024**2
                    pct = (downloaded / total * 100) if total else 0
                    print(f"\r  {mb:7.0f} MB  {pct:5.1f}%", end="", flush=True)
        print()

        size = tmp_path.stat().st_size
        if total and size < total * 0.99:
            print(f"  [WARN] incomplete: got {size} of {total} bytes")
            tmp_path.unlink(missing_ok=True)
            return False

        tmp_path.rename(output_path)
        return True

    except Exception as exc:
        print(f"\n  [ERR] {exc}")
        tmp_path.unlink(missing_ok=True)
        return False


print(f"Synscapes download — 41 chunks, ~337 GB total")
print(f"Output: {OUTPUT_DIR.resolve()}\n")

session = make_session()
failed = []

for i in range(NUM_CHUNKS):
    chunk_num = f"{i:02d}"
    filename = f"synscapes.tar.gz.{chunk_num}"
    url = f"{BASE_URL}{filename}"
    output_path = OUTPUT_DIR / filename

    if output_path.exists() and output_path.stat().st_size >= EXPECTED_SIZE:
        size_gb = output_path.stat().st_size / 1024**3
        print(f"[{i+1:2d}/{NUM_CHUNKS}] {filename}  ✓ exists ({size_gb:.2f} GB)")
        continue

    # Remove stale/partial files
    if output_path.exists():
        print(f"[{i+1:2d}/{NUM_CHUNKS}] {filename}  stale ({output_path.stat().st_size/1024**3:.2f} GB) — re-downloading")
        output_path.unlink()

    print(f"[{i+1:2d}/{NUM_CHUNKS}] {filename}  downloading...")

    ok = False
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            wait = min(2 ** attempt, 120)
            print(f"  Attempt {attempt}/{MAX_ATTEMPTS}, waiting {wait}s...")
            time.sleep(wait)
            session = make_session()   # fresh session / new DNS lookup

        ok = download_chunk(session, url, output_path)
        if ok:
            size_gb = output_path.stat().st_size / 1024**3
            print(f"  ✓ saved {filename} ({size_gb:.2f} GB)")
            break

    if not ok:
        print(f"  ✗ GAVE UP on {filename} after {MAX_ATTEMPTS} attempts")
        failed.append(filename)

print()
if failed:
    print(f"✗ {len(failed)} chunk(s) still failed: {', '.join(failed)}")
else:
    total_gb = sum(p.stat().st_size for p in OUTPUT_DIR.glob("synscapes.tar.gz.*")) / 1024**3
    print(f"✓ All 41 chunks downloaded!  Total on disk: {total_gb:.1f} GB")
    print(f"\nNext — extract:")
    print(f"  cd Datasets/Synscapes && cat synscapes.tar.gz.* | tar xvz -C .")

