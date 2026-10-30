"""Step 4: download the sampled shards in full.

Rules:
- Downloads the sample shards listed in data/theStack/shards.json (not the probes), at
  the pinned revision.
- Each file is streamed to a .tmp file. Its SHA-256 is compared with the one in
  shards.json, and only then is it renamed.
- Shards already downloaded are skipped.

Output: data/theStack/raw/part-NNNNN.parquet, about 17 GB for 45 shards.

Usage: uv run pipeline/theStack/download_shards.py [--workers 4]
Takes 30 to 60 minutes, depending on the connection.
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import requests

DATA_DIR = Path("data/theStack")
SHARDS_FILE = DATA_DIR / "shards.json"
OUT_DIR = DATA_DIR / "raw"
CHUNK_BYTES = 8 * 1024 * 1024


def download_shard(shard):
    """Download one shard and check its SHA-256. Returns a log line."""
    path = OUT_DIR / f"part-{shard['number']:05d}.parquet"
    if path.exists():
        return f"shard {shard['number']:05d}: already downloaded"

    start_time = time.time()
    tmp_path = path.with_name(path.name + ".tmp")
    checksum = hashlib.sha256()
    with requests.get(shard["url"], stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(tmp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                handle.write(chunk)
                checksum.update(chunk)

    if checksum.hexdigest() != shard["sha256"]:
        tmp_path.unlink()
        raise ValueError(f"shard {shard['number']}: SHA-256 differs from shards.json")
    os.replace(tmp_path, path)

    megabytes = path.stat().st_size / 1e6
    seconds = time.time() - start_time
    return f"shard {shard['number']:05d}: {megabytes:,.0f} MB in {seconds:.0f}s, SHA-256 OK"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4, help="shards downloaded at the same time")
    args = parser.parse_args()

    with open(SHARDS_FILE) as handle:
        manifest = json.load(handle)
    base_url = f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/"

    shards = []
    for shard in manifest["sample"]:
        shard_with_url = dict(shard)
        shard_with_url["url"] = base_url + shard["path"]
        shards.append(shard_with_url)

    total_gigabytes = sum(shard["size_bytes"] for shard in shards) / 1e9
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {len(shards)} shards ({total_gigabytes:.1f} GB) with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as executor:
        for line in executor.map(download_shard, shards):
            print(line, flush=True)
    print("done")


if __name__ == "__main__":
    main()
