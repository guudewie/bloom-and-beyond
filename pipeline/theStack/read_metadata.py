"""Step 2: read the file metadata of the sampled shards, without the file contents.

A shard is about 430 MB, and almost all of that is the `files[].content` column.
Parquet stores each column separately, so reading only the metadata columns over HTTP
range requests downloads about 6 MB per shard. DuckDB's `unnest(files)` downloads the
whole content column (380 MB for shard 0), so it is not used here.

Rules:
- Reads the sample and probe shards listed in data/theStack/shards.json, at its pinned revision.
- Columns: repo_id, repo_path, num_files, and per file language, size_bytes,
  license_type, is_vendor and file_path. Never content.
- Per shard it writes two files to data/theStack/metadata/:
    shard-NNNNN.repos.parquet: one row per repository (shard, row_in_shard, repo_id, repo_path, num_files)
    shard-NNNNN.files.parquet: one row per file (shard, row_in_shard, then the file fields)
  `row_in_shard` is the repository's position in the shard, which the ordering check needs.
- Files are written as .tmp and then renamed. Shards already written are skipped.
- Checks: the remote file size equals the size in shards.json, the row count equals
  the Parquet footer, and each repository's num_files equals the length of its files list.

Usage: uv run pipeline/theStack/read_metadata.py [--workers 6]
Takes about 3 minutes for 33 shards and downloads about 200 MB.
"""

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

DATA_DIR = Path("data/theStack")
SHARDS_FILE = DATA_DIR / "shards.json"
OUT_DIR = DATA_DIR / "metadata"

REPO_COLUMNS = ["repo_id", "repo_path", "num_files"]
FILE_FIELDS = ["language", "size_bytes", "license_type", "is_vendor", "file_path"]


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file that downloads byte ranges over HTTP.

    pyarrow first reads the Parquet footer, then asks only for the byte ranges of the
    columns it needs, so nothing else is downloaded. `bytes_fetched` counts what was.
    """

    def __init__(self, url):
        self.session = requests.Session()
        response = self.session.head(url, allow_redirects=True, timeout=60)
        response.raise_for_status()
        self.url = response.url  # the storage address after the Hub's redirect
        self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position = self.position + offset
        else:
            self.position = self.size + offset
        return self.position

    def read(self, size=-1):
        if size < 0:
            end = self.size
        else:
            end = min(self.position + size, self.size)
        if end <= self.position:
            return b""
        data = self.get_range(self.position, end)
        self.position = end
        self.bytes_fetched = self.bytes_fetched + len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def get_range(self, start, end, attempts=5):
        """Download bytes [start, end), retrying with growing pauses."""
        headers = {"Range": f"bytes={start}-{end - 1}"}
        for attempt in range(attempts):
            try:
                response = self.session.get(self.url, headers=headers, timeout=120)
                response.raise_for_status()
                if len(response.content) == end - start:
                    return response.content
                print(f"bytes {start}-{end}: got {len(response.content)} bytes, retrying")
            except requests.RequestException as error:
                print(f"bytes {start}-{end}: {error}, retrying")
            time.sleep(2**attempt)
        raise IOError(f"could not read bytes {start}-{end} of {self.url}")


def write_parquet(table, path):
    """Write a table to path via a .tmp file, so a crash never leaves a half-written file."""
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, path)


def read_shard(shard):
    """Read one shard's metadata and write its repos and files tables. Returns a log line."""
    number = shard["number"]
    repos_path = OUT_DIR / f"shard-{number:05d}.repos.parquet"
    files_path = OUT_DIR / f"shard-{number:05d}.files.parquet"
    if repos_path.exists() and files_path.exists():
        return f"shard {number:05d}: already written"

    start_time = time.time()
    remote = HttpRangeFile(shard["url"])
    if remote.size != shard["size_bytes"]:
        raise ValueError(f"shard {number}: size {remote.size} differs from shards.json ({shard['size_bytes']})")

    parquet_file = pq.ParquetFile(remote, pre_buffer=True)
    columns = REPO_COLUMNS + [f"files.list.element.{field}" for field in FILE_FIELDS]
    table = parquet_file.read(columns=columns)

    repo_count = table.num_rows
    if repo_count != parquet_file.metadata.num_rows:
        raise ValueError(f"shard {number}: read {repo_count} rows, footer says {parquet_file.metadata.num_rows}")

    files_per_repo = pc.list_value_length(table["files"]).to_numpy()
    if not np.array_equal(files_per_repo, table["num_files"].to_numpy()):
        raise ValueError(f"shard {number}: num_files differs from the length of files")

    rows = np.arange(repo_count)
    repos = pa.table(
        {
            "shard": np.full(repo_count, number, dtype=np.int32),
            "row_in_shard": rows,
            "repo_id": table["repo_id"],
            "repo_path": table["repo_path"],
            "num_files": table["num_files"],
        }
    )

    # One row per file: each repository's row number is repeated once per file.
    all_files = pc.list_flatten(table["files"]).combine_chunks()
    file_count = len(all_files)
    file_columns = {
        "shard": np.full(file_count, number, dtype=np.int32),
        "row_in_shard": np.repeat(rows, files_per_repo),
    }
    for field in FILE_FIELDS:
        file_columns[field] = all_files.field(field)
    files = pa.table(file_columns)

    write_parquet(repos, repos_path)
    write_parquet(files, files_path)

    seconds = time.time() - start_time
    megabytes = remote.bytes_fetched / 1e6
    return f"shard {number:05d}: {repo_count:,} repos, {file_count:,} files, {megabytes:.1f} MB, {seconds:.0f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6, help="shards read at the same time")
    args = parser.parse_args()

    with open(SHARDS_FILE) as handle:
        manifest = json.load(handle)
    base_url = f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/"

    # The sample and the probes may overlap; read each shard once.
    shards_by_number = {}
    for shard in manifest["sample"] + manifest["probes"]:
        shard_with_url = dict(shard)
        shard_with_url["url"] = base_url + shard["path"]
        shards_by_number[shard["number"]] = shard_with_url
    shards = [shards_by_number[number] for number in sorted(shards_by_number)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"reading {len(shards)} shards with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as executor:
        for line in executor.map(read_shard, shards):
            print(line, flush=True)
    print("done")


if __name__ == "__main__":
    main()
