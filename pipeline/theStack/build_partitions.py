"""Step 6: cut the code files into partitions of 250 KB.

Sets, like Wikipedia's:
  code_train, code_heldout: every extracted file, by split
  python_train, python_heldout: only the Python files, by split
Samples copy whole training partitions and keep their partition ids:
  dev_code, dev_python: 1,000 evenly spaced partitions each (building and debugging only)
  evolution_code: evenly spaced code_train partitions, as many as python_train has, so
  both arms search on equally many partitions

Rule (the same as for Wikipedia, with files in place of articles): a set's files are
taken in the dataset's own order and cut into partitions of 250 KB of text (UTF-8
bytes). A file belongs to the partition in which its first byte falls. Partition ids
are consecutive from 0. Python files also appear in the code sets; the Python
partitions are cut separately.

The dataset's own order is: shard, then the repository's row in the shard, then the
file's place in the repository's file list. Within a shard the dataset stores
repositories A to Z by name, so each repository's files stay together. This plays the
role of page_id for Wikipedia: an order we take from the source rather than choose.

How:
1. Every file gets its position in that order, file_number, from the metadata only.
2. The files are written in file_number order to sorted/, one file per shard, so
   memory never holds more than one shard.
3. Partitions are assigned per set from file_number and text_bytes.
4. Each set is written in chunks of 2,000 partitions, each read from a file_number
   range of sorted/, so no query holds more than one chunk.

Checks: no repository appears in two shards, the position key is unique, no file is
larger than a partition, sorted/ has every file, and each written set matches its
boundary table (files, partitions and text bytes).

Output (data/theStack/partitions_250kb/):
  <set>/part-NNNNN.parquet  partition_id, file_number, repo_id, repo_path, file_path, language, text;
                            sorted by partition_id, then file_number; 2,000 partitions per file
                            (samples: one file)
  boundaries/<set>.parquet  partition_id, first_file_number, last_file_number, files, text_bytes
  manifest.json             rules, inputs, sizes and file list per set
Finished files are skipped, so the script can be rerun after an interruption.

Usage: uv run pipeline/theStack/build_partitions.py
Takes about 10 to 20 minutes.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np

import linguist

DATA_DIR = Path("data/theStack")
SHARDS_FILE = DATA_DIR / "shards.json"
FILES_DIR = DATA_DIR / "files"
FILES = FILES_DIR / "*.parquet"
SORTED_DIR = DATA_DIR / "sorted"
OUT_DIR = DATA_DIR / "partitions_250kb"
TEMP_DIR = DATA_DIR / "duckdb_tmp"

PARTITION_BYTES = 250_000
PARTITIONS_PER_FILE = 2_000
ROW_GROUP_ROWS = 8_192

# Set name -> condition on the file table.
SETS = {
    "code_train": "split = 'train'",
    "code_heldout": "split = 'heldout'",
    "python_train": "split = 'train' AND language = 'Python'",
    "python_heldout": "split = 'heldout' AND language = 'Python'",
}

# Sample name -> (training set it is drawn from, size). The size is a number of
# partitions, or the name of a set whose partition count it matches.
SAMPLES = {
    "dev_code": ("code_train", 1_000),
    "dev_python": ("python_train", 1_000),
    "evolution_code": ("code_train", "python_train"),
}


def number_files(db):
    """Give every file its position in the partition order. Reads no text."""
    db.execute(f"""
        CREATE TABLE file_order AS
        SELECT
            shard,
            row_in_shard,
            file_index,
            repo_id,
            split,
            language,
            text_bytes,
            row_number() OVER (ORDER BY shard, row_in_shard, file_index) - 1 AS file_number
        FROM read_parquet('{FILES}')
    """)

    file_count, distinct_keys = db.execute("""
        SELECT count(*), count(DISTINCT (shard, row_in_shard, file_index)) FROM file_order
    """).fetchone()
    if file_count != distinct_keys:
        raise ValueError(f"{file_count - distinct_keys} files share shard, row_in_shard and file_index")

    largest = db.execute("SELECT max(text_bytes) FROM file_order").fetchone()[0]
    if largest > PARTITION_BYTES:
        raise ValueError(f"a file has {largest} bytes, more than one partition ({PARTITION_BYTES})")

    split_repos = db.execute("""
        SELECT count(*) FROM (
            SELECT repo_id
            FROM file_order
            GROUP BY repo_id
            HAVING count(DISTINCT shard) > 1
        )
    """).fetchone()[0]
    if split_repos > 0:
        raise ValueError(f"{split_repos} repositories appear in more than one shard")

    print(f"  {file_count:,} files numbered", flush=True)


def write_sorted_files(db):
    """Write every file with its text in file_number order, one output file per shard."""
    SORTED_DIR.mkdir(parents=True, exist_ok=True)
    shard_numbers = [row[0] for row in db.execute("SELECT DISTINCT shard FROM file_order ORDER BY shard").fetchall()]
    for number in shard_numbers:
        in_path = FILES_DIR / f"shard-{number:05d}.parquet"
        out_path = SORTED_DIR / f"shard-{number:05d}.parquet"
        if out_path.exists():
            continue
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        db.execute(f"""
            COPY (
                SELECT
                    file_order.file_number,
                    files.repo_id,
                    files.repo_path,
                    files.file_path,
                    files.language,
                    files.text
                FROM read_parquet('{in_path}') AS files
                JOIN file_order USING (shard, row_in_shard, file_index)
                ORDER BY file_order.file_number
            ) TO '{tmp_path}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP_ROWS})
        """)

        written = db.execute(f"SELECT count(*) FROM read_parquet('{tmp_path}')").fetchone()[0]
        expected = db.execute("SELECT count(*) FROM file_order WHERE shard = ?", [number]).fetchone()[0]
        if written != expected:
            raise ValueError(f"shard {number}: wrote {written} files, expected {expected}")
        os.replace(tmp_path, out_path)
    print(f"  {len(shard_numbers)} shards in sorted/", flush=True)


def create_assignments(db):
    """One row per (set, file): its partition id under the 250 KB rule."""
    member_queries = []
    for set_name, condition in SETS.items():
        member_queries.append(
            f"SELECT '{set_name}' AS set_name, file_number, text_bytes FROM file_order WHERE {condition}"
        )
    members = " UNION ALL ".join(member_queries)

    # start_byte is where a file starts in its set's text; start_byte // PARTITION_BYTES
    # is its partition before renumbering. dense_rank renumbers the partitions from 0
    # without gaps, as in the Wikipedia script. (Gaps cannot occur here, since no file
    # is larger than a partition.)
    db.execute(f"""
        CREATE TABLE assignments AS
        WITH members AS ({members}),
        offsets AS (
            SELECT
                set_name,
                file_number,
                text_bytes,
                sum(text_bytes) OVER (PARTITION BY set_name ORDER BY file_number) - text_bytes AS start_byte
            FROM members
        )
        SELECT
            set_name,
            file_number,
            text_bytes,
            (dense_rank() OVER (PARTITION BY set_name ORDER BY start_byte // {PARTITION_BYTES}) - 1)::INTEGER
                AS partition_id
        FROM offsets
    """)


def partition_count(db, set_name):
    return db.execute(
        "SELECT max(partition_id) + 1 FROM assignments WHERE set_name = ?", [set_name]
    ).fetchone()[0]


def write_partition_rows(db, set_name, partition_filter, path):
    """Write the files of the chosen partitions of a set, read from the sorted file."""
    first_file, last_file = db.execute(f"""
        SELECT min(file_number), max(file_number)
        FROM assignments
        WHERE set_name = '{set_name}' AND {partition_filter}
    """).fetchone()
    tmp_path = path.with_name(path.name + ".tmp")
    db.execute(f"""
        COPY (
            SELECT
                chosen.partition_id,
                sorted.file_number,
                sorted.repo_id,
                sorted.repo_path,
                sorted.file_path,
                sorted.language,
                sorted.text
            FROM read_parquet('{SORTED_DIR}/*.parquet') AS sorted
            JOIN (
                SELECT file_number, partition_id
                FROM assignments
                WHERE set_name = '{set_name}' AND {partition_filter}
            ) AS chosen USING (file_number)
            WHERE sorted.file_number BETWEEN {first_file} AND {last_file}
            ORDER BY chosen.partition_id, sorted.file_number
        ) TO '{tmp_path}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP_ROWS})
    """)
    os.replace(tmp_path, path)


def write_set(db, set_name):
    """Write one set in files of PARTITIONS_PER_FILE partitions. Returns the file names."""
    count = partition_count(db, set_name)
    folder = OUT_DIR / set_name
    folder.mkdir(parents=True, exist_ok=True)
    file_names = []
    for index, first_partition in enumerate(range(0, count, PARTITIONS_PER_FILE)):
        last_partition = min(first_partition + PARTITIONS_PER_FILE, count) - 1
        path = folder / f"part-{index:05d}.parquet"
        file_names.append(path.name)
        if path.exists():
            continue
        start_time = time.time()
        partition_filter = f"partition_id BETWEEN {first_partition} AND {last_partition}"
        write_partition_rows(db, set_name, partition_filter, path)
        seconds = time.time() - start_time
        print(f"  {set_name}/{path.name}: partitions {first_partition}-{last_partition} ({seconds:.0f}s)", flush=True)
    write_boundaries(db, set_name, set_name, "TRUE")
    return file_names


def write_sample(db, sample_name, source_set, size):
    """Write evenly spaced whole partitions of a training set, keeping their ids. Returns the file names."""
    if isinstance(size, int):
        count = size
    else:
        count = partition_count(db, size)
    source_count = partition_count(db, source_set)
    chosen = np.unique(np.linspace(0, source_count - 1, count).round().astype(int)).tolist()

    db.execute("CREATE OR REPLACE TEMP TABLE sample_ids AS SELECT unnest(?::INTEGER[]) AS partition_id", [chosen])
    partition_filter = "partition_id IN (SELECT partition_id FROM sample_ids)"

    folder = OUT_DIR / sample_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "part-00000.parquet"
    if not path.exists():
        write_partition_rows(db, source_set, partition_filter, path)
    write_boundaries(db, sample_name, source_set, partition_filter)
    print(f"  {sample_name}: {len(chosen):,} partitions from {source_set}", flush=True)
    return [path.name]


def write_boundaries(db, name, source_set, partition_filter):
    """Write one row per partition: its first and last file, number of files and text bytes."""
    folder = OUT_DIR / "boundaries"
    folder.mkdir(parents=True, exist_ok=True)
    db.execute(f"""
        COPY (
            SELECT
                partition_id,
                min(file_number) AS first_file_number,
                max(file_number) AS last_file_number,
                count(*) AS files,
                sum(text_bytes) AS text_bytes
            FROM assignments
            WHERE set_name = '{source_set}' AND {partition_filter}
            GROUP BY partition_id
            ORDER BY partition_id
        ) TO '{folder / name}.parquet' (FORMAT parquet)
    """)


def verify(db, name):
    """Compare the written files with the boundary table: files, partitions and text bytes."""
    written = db.execute(f"""
        SELECT count(*), count(DISTINCT partition_id), sum(strlen(text))
        FROM read_parquet('{OUT_DIR / name}/*.parquet')
    """).fetchone()
    expected = db.execute(f"""
        SELECT sum(files), count(*), sum(text_bytes)
        FROM read_parquet('{OUT_DIR / "boundaries" / name}.parquet')
    """).fetchone()

    files, partitions, text_bytes = int(written[0]), int(written[1]), int(written[2])
    matches = (files, partitions, text_bytes) == (int(expected[0]), int(expected[1]), int(expected[2]))
    status = "OK" if matches else "MISMATCH"
    print(
        f"  {name:<16} {status}: {files:>10,} files, {partitions:>7,} partitions, {text_bytes / 1e9:6.2f} GB",
        flush=True,
    )
    return {"files": files, "partitions": partitions, "text_bytes": text_bytes, "verified": matches}


def main():
    start_time = time.time()
    with open(SHARDS_FILE) as handle:
        shards = json.load(handle)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute(f"SET temp_directory = '{TEMP_DIR}'")
    db.execute("SET memory_limit = '8GB'")

    print("numbering files", flush=True)
    number_files(db)
    print("writing the files in order", flush=True)
    write_sorted_files(db)
    print("assigning partitions", flush=True)
    create_assignments(db)

    file_names = {}
    for set_name in SETS:
        print(f"writing {set_name}", flush=True)
        file_names[set_name] = write_set(db, set_name)
    for sample_name, (source_set, size) in SAMPLES.items():
        print(f"writing {sample_name}", flush=True)
        file_names[sample_name] = write_sample(db, sample_name, source_set, size)

    print("verifying", flush=True)
    sets = {}
    for name, names in file_names.items():
        result = verify(db, name)
        result["files_written"] = names
        sets[name] = result

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": shards["dataset"],
        "revision": shards["revision"],
        "shard_seed": shards["seed"],
        "shards": [shard["number"] for shard in shards["sample"]],
        "linguist_commit": linguist.LINGUIST_COMMIT,
        "file_filter": "Linguist type `programming`, is_vendor = false, at most 250,000 bytes; no license filter",
        "split_rule": "held-out if int(md5(str(repo_id))[:8], 16) % 100 < 20, else training",
        "partition_bytes": PARTITION_BYTES,
        "partition_rule": (
            "Files of a set in the dataset's own order (shard, row in shard, place in the repository's "
            "file list); a file belongs to the "
            "partition in which its first byte falls (cumulative UTF-8 text bytes // 250,000); partition "
            "ids renumbered consecutively from 0. Samples: evenly spaced whole partitions of a training "
            "set, ids kept."
        ),
        "samples": {name: {"source": source, "size": size} for name, (source, size) in SAMPLES.items()},
        "sets": sets,
    }
    manifest_path = OUT_DIR / "manifest.json"
    tmp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp_path, manifest_path)

    all_verified = all(result["verified"] for result in sets.values())
    minutes = (time.time() - start_time) / 60
    if all_verified:
        print(f"all sets verified in {minutes:.1f} min")
    else:
        raise SystemExit(f"VERIFICATION FAILED after {minutes:.1f} min")


if __name__ == "__main__":
    main()
