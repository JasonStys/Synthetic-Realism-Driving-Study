#!/usr/bin/env python3
"""
Extract Synscapes multi-part tar.gz archive.
Streams all chunks in sequence through a single tarfile reader.
"""
import tarfile
import time
from pathlib import Path

CHUNKS_DIR = Path("Datasets/Synscapes")
OUT_DIR = Path("Datasets/Synscapes")
NUM_CHUNKS = 41
PROGRESS_EVERY = 500   # print line every N files


class MultiChunkStream:
    """File-like object that reads sequentially through all chunk files."""

    def __init__(self, chunk_paths: list[Path]):
        self._paths = chunk_paths
        self._idx = 0
        self._fh = open(chunk_paths[0], "rb") if chunk_paths else None
        self._pos = 0
        self._read_buffer = b""

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        result = bytearray()
        remaining = size if size > 0 else 2**62
        while remaining > 0 and self._fh is not None:
            data = self._fh.read(min(remaining, 4 * 1024 * 1024))
            if data:
                result.extend(data)
                remaining -= len(data)
            else:
                # advance to next chunk
                self._fh.close()
                self._idx += 1
                if self._idx < len(self._paths):
                    print(f"  → chunk {self._idx}/{len(self._paths)-1}: {self._paths[self._idx].name}")
                    self._fh = open(self._paths[self._idx], "rb")
                else:
                    self._fh = None
                    break
        return bytes(result)

    def readable(self):
        return True

    def writable(self):
        return False

    def seekable(self):
        return False


def main():
    chunk_paths = sorted(CHUNKS_DIR.glob("synscapes.tar.gz.*"))
    # Filter to only numeric-extension chunks (e.g. .00, .01 … .40)
    chunk_paths = [p for p in chunk_paths if p.suffix[1:].isdigit()]

    if len(chunk_paths) != NUM_CHUNKS:
        print(f"[WARN] Expected {NUM_CHUNKS} chunks, found {len(chunk_paths)}")
        missing = set(f"{i:02d}" for i in range(NUM_CHUNKS)) - {p.suffix[1:] for p in chunk_paths}
        if missing:
            print(f"  Missing: {sorted(missing)}")

    print(f"Extracting {len(chunk_paths)} chunks → {OUT_DIR.resolve()}")
    print(f"Starting with: {chunk_paths[0].name}\n")

    stream = MultiChunkStream(chunk_paths)
    count = 0
    errors = 0
    start = time.time()

    with tarfile.open(fileobj=stream, mode="r|gz") as tf:
        for member in tf:
            try:
                tf.extract(member, path=OUT_DIR, filter="data")
                count += 1
                if count % PROGRESS_EVERY == 0:
                    elapsed = time.time() - start
                    rate = count / elapsed
                    print(f"  [{count:6d} files]  {elapsed/60:.1f} min  ({rate:.0f} files/sec)  last: {member.name}")
            except Exception as e:
                print(f"  [ERR] {member.name}: {e}")
                errors += 1

    elapsed = time.time() - start
    print(f"\n✓ Done — {count} files extracted in {elapsed/60:.1f} min  ({errors} errors)")
    print(f"  Output: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
