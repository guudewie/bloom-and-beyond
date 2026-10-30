"""Step 2: convert the dump files (.json.bz2) to Parquet, one output file per dump file.

Rules:
- Keep real articles with non-empty text, and only the columns the experiments need.
- Drop rows with page_type "redirect", redirects the dump did not mark as such (text
  starting with "REDIRECT ", for example redirects to Draft: pages), other page types,
  and empty articles. Rows without a page_type are real articles and are kept (13 rows).
- The dump's JSON can contain lone surrogates (\\ud800 and so on), which are not valid
  UTF-8 and cannot be stored in Parquet. They are replaced with U+FFFD.
- The rows stay in dump order, so this is a faithful copy. Sorting happens in
  build_partitions.py.

Each .bz2 is streamed through `bzcat`, never unpacked to disk, with one worker process
per input file.

Checks:
- Before starting, each dump file's size must match the Wikimedia listing (expected.txt).
- Each output's row count must equal the number of articles counted while reading.

Output: data/wikipedia/parquet/enwiki_content-<snapshot>-NNNNN.parquet with
  page_id, title, text, category, wikibase_item, weighted_tags, template, create_timestamp
plus conversion_stats.jsonl (counts per file), appended to on every run.
Written as .tmp and then renamed. Files already converted are skipped.

Usage: uv run pipeline/wikipedia/convert_cirrus.py [--limit N] [--workers N]
Takes about 15 minutes with 4 workers. --limit converts only the first N files, for testing.
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path("data/wikipedia")
RAW_DIR = DATA_DIR / "raw/cirrus/20260906"
OUT_DIR = DATA_DIR / "parquet"

SCHEMA = pa.schema([
    ("page_id", pa.int64()),
    ("title", pa.string()),
    ("text", pa.string()),
    ("category", pa.list_(pa.string())),
    ("wikibase_item", pa.string()),
    ("weighted_tags", pa.list_(pa.string())),
    ("template", pa.list_(pa.string())),
    ("create_timestamp", pa.timestamp("s", tz="UTC")),
])
LIST_COLUMNS = ("category", "weighted_tags", "template")
BATCH_ROWS = 10_000


def check_sizes(paths):
    """Compare the dump files with the sizes in the Wikimedia listing."""
    expected = {}
    with open(RAW_DIR / "expected.txt") as handle:
        for line in handle:
            name, size = line.split()
            expected[name] = int(size)

    names = {path.name for path in paths}
    if names != set(expected):
        raise ValueError(f"dump files differ from the listing: {sorted(names ^ set(expected))}")
    for path in paths:
        if path.stat().st_size != expected[path.name]:
            raise ValueError(f"{path.name}: {path.stat().st_size} bytes, the listing says {expected[path.name]}")


def utf8_safe(text):
    """Return (text that is valid UTF-8, its length in UTF-8 bytes, whether it had to be fixed)."""
    try:
        return text, len(text.encode("utf-8")), False
    except UnicodeEncodeError:
        fixed = text.encode("utf-8", "replace").decode("utf-8")
        return fixed, len(fixed.encode("utf-8")), True


def empty_columns():
    return {name: [] for name in SCHEMA.names}


def write_batch(writer, columns):
    """Write one row group. Returns True if list values or wikibase_item had to be fixed."""
    fixed = False
    try:
        arrays = [pa.array(columns[field.name], type=field.type) for field in SCHEMA]
    except (UnicodeEncodeError, pa.ArrowInvalid):
        for name in LIST_COLUMNS:
            columns[name] = [[utf8_safe(value)[0] for value in values] for values in columns[name]]
        columns["wikibase_item"] = [value and utf8_safe(value)[0] for value in columns["wikibase_item"]]
        arrays = [pa.array(columns[field.name], type=field.type) for field in SCHEMA]
        fixed = True
    writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=SCHEMA))
    return fixed


def convert_file(in_path):
    """Convert one dump file. Returns its counts. Runs in a worker process."""
    out_path = OUT_DIR / (in_path.name.removesuffix(".json.bz2") + ".parquet")
    if out_path.exists():
        return {"file": in_path.name, "skipped": "output exists"}

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    stats = {
        "file": in_path.name,
        "rows": 0,
        "redirects": 0,
        "redirect_like": 0,
        "other_page_types": 0,
        "missing_page_type": 0,
        "empty_text": 0,
        "articles": 0,
        "text_bytes": 0,
        "sanitized_rows": 0,
        "sanitized_batches": 0,
    }
    start_time = time.time()
    process = subprocess.Popen(["bzcat", str(in_path)], stdout=subprocess.PIPE)
    try:
        with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
            columns = empty_columns()
            for line in process.stdout:
                document = json.loads(line)
                if len(document) == 1 and "index" in document:  # bulk-format action line
                    continue
                stats["rows"] += 1

                page_type = document.get("page_type")
                if page_type == "redirect":
                    stats["redirects"] += 1
                    continue
                if page_type is None:  # a few real articles lack the field; they are kept
                    stats["missing_page_type"] += 1
                elif page_type != "primary":
                    stats["other_page_types"] += 1
                    continue

                text, text_bytes, text_fixed = utf8_safe(document.get("text") or "")
                if not text:
                    stats["empty_text"] += 1
                    continue
                if text.startswith("REDIRECT "):  # a redirect not marked as such, e.g. to a Draft: page
                    stats["redirect_like"] += 1
                    continue
                title, _, title_fixed = utf8_safe(document["title"])
                created = document.get("create_timestamp")

                columns["page_id"].append(document["page_id"])
                columns["title"].append(title)
                columns["text"].append(text)
                columns["wikibase_item"].append(document.get("wikibase_item"))
                columns["create_timestamp"].append(datetime.fromisoformat(created) if created else None)
                for name in LIST_COLUMNS:
                    columns[name].append(document.get(name) or [])

                stats["articles"] += 1
                stats["text_bytes"] += text_bytes
                stats["sanitized_rows"] += text_fixed or title_fixed
                if len(columns["page_id"]) >= BATCH_ROWS:
                    stats["sanitized_batches"] += write_batch(writer, columns)
                    columns = empty_columns()
            if columns["page_id"]:
                stats["sanitized_batches"] += write_batch(writer, columns)

        if process.wait() != 0:
            raise RuntimeError(f"bzcat exited with {process.returncode}")
        written = pq.read_metadata(tmp_path).num_rows
        if written != stats["articles"]:
            raise ValueError(f"{in_path.name}: wrote {written} rows, counted {stats['articles']} articles")
    except BaseException:
        process.kill()
        tmp_path.unlink(missing_ok=True)
        raise

    os.replace(tmp_path, out_path)
    stats["parquet_bytes"] = out_path.stat().st_size
    stats["seconds"] = round(time.time() - start_time, 1)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="convert only the first N files (for testing)")
    parser.add_argument("--workers", type=int, default=4, help="files at a time (each also runs one bzcat)")
    args = parser.parse_args()

    paths = sorted(RAW_DIR.glob("*.json.bz2"))
    check_sizes(paths)
    paths = paths[:args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool, open(OUT_DIR / "conversion_stats.jsonl", "a") as log:
        futures = {pool.submit(convert_file, path): path for path in paths}
        for future in as_completed(futures):
            try:
                stats = future.result()
            except Exception as error:
                failed += 1
                stats = {"file": futures[future].name, "error": repr(error)}
            line = json.dumps(stats)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

    print(f"done: {len(paths) - failed} of {len(paths)} files converted or skipped, {failed} failed")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
