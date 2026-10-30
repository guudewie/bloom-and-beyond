"""Step 5: extract the code files from the downloaded shards, one row per file.

Rules:
- A file is kept if its language is a programming language (linguist.py), it is not
  vendored (`is_vendor = false`), and it is at most MAX_FILE_BYTES (250 KB, one
  partition). The license is not filtered (Decision Log 8.1). The size limit removes
  0.14% of files but 31% of code bytes, mostly generated build output.
- Split per repository, with the same rule as Wikipedia uses per article: held-out if
  the first 8 hex digits of md5(repo_id as decimal text), mod 100, are below 20, and
  training otherwise. It is a fixed hash, so no seed is needed, and a repository is
  never split.
- A file whose path and content both repeat within its repository is kept once.
  (3 of 7.7M file rows in the sample.)
- text_bytes is strlen(content), the UTF-8 byte count.
- Each file keeps its place in the dataset: shard, row_in_shard (the repository's row
  in the shard, counted from 0) and file_index (its place in the repository's file
  list, counted from 1). The partitions follow this order (build_partitions.py).

Checks against step 2's metadata, which was read independently from the same shard:
- Before removing repeats, the kept files match the metadata with the same filter, in
  number and in bytes.
- strlen(content) equals the dataset's own size_bytes for every kept file.

Output: data/theStack/files/shard-NNNNN.parquet with
  shard, row_in_shard, file_index, repo_id, repo_path, file_path, content_id, language,
  split, text_bytes, text
Written as .tmp and then renamed. Shards already written are skipped.

Usage: uv run pipeline/theStack/extract_files.py
Takes about 1 minute per shard. One shard at a time, so it fits in 16 GB of memory.
"""

import json
import os
import time
from pathlib import Path

import duckdb

import linguist

DATA_DIR = Path("data/theStack")
SHARDS_FILE = DATA_DIR / "shards.json"
RAW_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"
OUT_DIR = DATA_DIR / "files"
TEMP_DIR = DATA_DIR / "duckdb_tmp"

HELD_OUT_PERCENT = 20
MAX_FILE_BYTES = 250_000  # the partition size, so no file is larger than a partition


def extract_shard(db, number):
    """Extract one shard's code files and check them. Returns a log line."""
    raw_path = RAW_DIR / f"part-{number:05d}.parquet"
    metadata_path = METADATA_DIR / f"shard-{number:05d}.files.parquet"
    out_path = OUT_DIR / f"shard-{number:05d}.parquet"
    if out_path.exists():
        return f"shard {number:05d}: already extracted"

    start_time = time.time()

    # Every kept file, before removing repeats, with the dataset's size_bytes for the check.
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE kept AS
        SELECT
            row_in_shard,
            file_index,
            repo_id,
            repo_path,
            file.file_path AS file_path,
            file.content_id AS content_id,
            file.language AS language,
            file.size_bytes AS size_bytes,
            strlen(file.content) AS text_bytes,
            file.content AS text
        FROM (
            -- file_row_number is the repository's row in the shard file; generate_subscripts
            -- numbers each file in the list that unnest takes apart.
            SELECT
                file_row_number AS row_in_shard,
                repo_id,
                repo_path,
                unnest(files) AS file,
                generate_subscripts(files, 1) AS file_index
            FROM read_parquet('{raw_path}', file_row_number = true)
        )
        WHERE file.language IN (SELECT language FROM programming)
          AND NOT file.is_vendor
          AND file.size_bytes <= {MAX_FILE_BYTES}
    """)

    # Check 1: the same filter on step 2's metadata gives the same files and bytes.
    kept_count, kept_bytes = db.execute("SELECT count(*), sum(size_bytes) FROM kept").fetchone()
    expected_count, expected_bytes = db.execute(f"""
        SELECT count(*), sum(size_bytes)
        FROM read_parquet('{metadata_path}')
        WHERE language IN (SELECT language FROM programming)
          AND NOT is_vendor
          AND size_bytes <= {MAX_FILE_BYTES}
    """).fetchone()
    if (kept_count, kept_bytes) != (expected_count, expected_bytes):
        raise ValueError(
            f"shard {number}: kept {kept_count} files / {kept_bytes} bytes, "
            f"metadata says {expected_count} / {expected_bytes}"
        )

    # Check 2: the UTF-8 length of the content equals the dataset's size_bytes.
    mismatches = db.execute("SELECT count(*) FROM kept WHERE text_bytes != size_bytes").fetchone()[0]
    if mismatches > 0:
        raise ValueError(f"shard {number}: {mismatches} files where strlen(content) differs from size_bytes")

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    db.execute(f"""
        COPY (
            SELECT
                {number} AS shard,
                row_in_shard,
                file_index,
                repo_id,
                repo_path,
                file_path,
                content_id,
                language,
                CASE
                    WHEN ('0x' || md5(CAST(repo_id AS VARCHAR))[1:8])::UBIGINT % 100 < {HELD_OUT_PERCENT}
                    THEN 'heldout'
                    ELSE 'train'
                END AS split,
                text_bytes,
                text
            FROM kept
            QUALIFY row_number() OVER (PARTITION BY repo_id, file_path, content_id ORDER BY file_index) = 1
        ) TO '{tmp_path}' (FORMAT parquet, COMPRESSION zstd)
    """)
    os.replace(tmp_path, out_path)

    written_count = db.execute(f"SELECT count(*) FROM read_parquet('{out_path}')").fetchone()[0]
    repeats = kept_count - written_count
    seconds = time.time() - start_time
    gigabytes = kept_bytes / 1e9
    return f"shard {number:05d}: {written_count:,} files, {gigabytes:.2f} GB, {repeats} repeats removed, {seconds:.0f}s"


def main():
    with open(SHARDS_FILE) as handle:
        manifest = json.load(handle)
    numbers = [shard["number"] for shard in manifest["sample"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute(f"SET temp_directory = '{TEMP_DIR}'")
    db.execute("SET memory_limit = '8GB'")

    programming = linguist.programming_languages()
    db.execute("CREATE TABLE programming (language VARCHAR)")
    db.executemany("INSERT INTO programming VALUES (?)", [[name] for name in programming])
    print(f"{len(programming)} programming languages (Linguist {linguist.LINGUIST_COMMIT[:8]})", flush=True)

    for number in numbers:
        print(extract_shard(db, number), flush=True)
    print("done")


if __name__ == "__main__":
    main()
