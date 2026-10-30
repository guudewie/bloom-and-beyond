"""Step 1: choose a seeded random sample of The Stack v3 train shards.

The Stack v3 train set (HuggingFaceCode/stack-v3-train) is stored as 8,192 Parquet
shards. Each row is one GitHub repository with its files. Repositories are spread
across shards by hash and only sorted by name within a shard, so a random set of
shards is a random set of repositories. check_sample.py tests this.

Rules:
- The dataset revision is pinned. The shard list is read from the Hub at that revision.
- The sample is sorted(random.Random(SEED).sample(range(8192), SAMPLE_SIZE)).
- Three probe shards (first, middle, last) are added for the ordering check only.
  They are not part of the sample.
- The output records, per shard, its path, size and LFS SHA-256, so later steps can
  check that they read the same files.

Output: data/theStack/shards.json. Skipped if it already exists.

Usage: uv run pipeline/theStack/sample_shards.py
Takes a few seconds (9 requests to the Hub API).
"""

import json
import os
import random
from pathlib import Path

import requests

DATASET = "HuggingFaceCode/stack-v3-train"
REVISION = "1f61b735bc0a5698345ce2196730f24bfa467f33"  # v3.1, 2026-09-25
EXPECTED_SHARD_COUNT = 8192
SEED = 20261029
SAMPLE_SIZE = 30

OUT_DIR = Path("data/theStack")
OUT_FILE = OUT_DIR / "shards.json"


def list_shards():
    """Return every Parquet shard at REVISION as a Hub tree entry, sorted by path."""
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/data"
    shards = []
    while url is not None:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        for entry in response.json():
            if entry["path"].endswith(".parquet"):
                shards.append(entry)
        # The API returns 1,000 entries per page and puts the next page in the Link header.
        next_page = response.links.get("next")
        if next_page is None:
            url = None
        else:
            url = next_page["url"]
    shards.sort(key=lambda entry: entry["path"])
    return shards


def shard_number(path):
    """Return the shard number from a path like data/part-01386-<uuid>-c000.snappy.parquet."""
    file_name = path.split("/")[-1]
    return int(file_name.split("-")[1])


def shard_record(entry):
    """Return the fields of a Hub tree entry that later steps need."""
    return {
        "number": shard_number(entry["path"]),
        "path": entry["path"],
        "size_bytes": entry["size"],
        "sha256": entry["lfs"]["oid"],
    }


def main():
    if OUT_FILE.exists():
        print(f"{OUT_FILE} already exists, nothing to do")
        return

    shards = list_shards()
    numbers = [shard_number(entry["path"]) for entry in shards]
    if numbers != list(range(EXPECTED_SHARD_COUNT)):
        raise SystemExit(f"expected shards 0 to {EXPECTED_SHARD_COUNT - 1}, found {len(numbers)} shards")

    rng = random.Random(SEED)
    sample = sorted(rng.sample(range(EXPECTED_SHARD_COUNT), SAMPLE_SIZE))
    probes = [0, EXPECTED_SHARD_COUNT // 2, EXPECTED_SHARD_COUNT - 1]

    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "shard_count": len(shards),
        "total_bytes": sum(entry["size"] for entry in shards),
        "seed": SEED,
        "sampler": "sorted(random.Random(seed).sample(range(shard_count), sample_size))",
        "sample": [shard_record(shards[number]) for number in sample],
        "probes": [shard_record(shards[number]) for number in probes],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = OUT_FILE.with_suffix(".json.tmp")
    with open(tmp_file, "w") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(tmp_file, OUT_FILE)

    print(f"{len(shards)} shards at revision {REVISION[:10]}")
    print(f"seed {SEED}, sample of {SAMPLE_SIZE}: {sample}")
    print(f"probes: {probes}")
    print(f"wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
