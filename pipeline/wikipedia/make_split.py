"""Step 3: assign every article to training or held-out, and mark the Military history subset.

Rules:
- Split per article: held-out if the first 8 hex digits of md5(page_id as decimal text),
  mod 100, are below 20, and training otherwise. It is a fixed hash, so no seed is needed.
  In plain Python: int(hashlib.md5(str(page_id).encode()).hexdigest()[:8], 16) % 100 < 20
- Military history: the article's weighted_tags has the exact entry
  ext.pageassessments.project/Military history|<weight>. It is not a category, and task
  forces are separate tags.
- text_bytes is strlen(text), the UTF-8 byte count.

Checks against step 2's conversion_stats.jsonl, counted while reading the dump: the number
of articles and their text bytes. Also, no page_id appears twice.

Output: data/wikipedia/splits/articles.parquet with
  page_id, split, military_history, text_bytes, create_timestamp; sorted by page_id
Written as .tmp and then renamed. An existing output is skipped.

Usage: uv run pipeline/wikipedia/make_split.py
Takes about a minute.
"""

import json
import os
from pathlib import Path

import duckdb

DATA_DIR = Path("data/wikipedia")
PARQUET_DIR = DATA_DIR / "parquet"
STATS_FILE = PARQUET_DIR / "conversion_stats.jsonl"
OUT_PATH = DATA_DIR / "splits/articles.parquet"
TEMP_DIR = DATA_DIR / "duckdb_tmp"

HELD_OUT_PERCENT = 20
MILITARY_HISTORY_TAG = "ext.pageassessments.project/Military history"


def expected_counts():
    """Articles and text bytes from the conversion stats. A rerun's lines replace earlier ones."""
    per_file = {}
    with open(STATS_FILE) as handle:
        for line in handle:
            stats = json.loads(line)
            if "articles" in stats:
                per_file[stats["file"]] = stats
    articles = sum(stats["articles"] for stats in per_file.values())
    text_bytes = sum(stats["text_bytes"] for stats in per_file.values())
    return articles, text_bytes


def write_split(db):
    tmp_path = OUT_PATH.with_name(OUT_PATH.name + ".tmp")
    db.execute(f"""
        COPY (
            SELECT
                page_id,
                CASE
                    WHEN ('0x' || md5(CAST(page_id AS VARCHAR))[1:8])::UBIGINT % 100 < {HELD_OUT_PERCENT}
                    THEN 'heldout'
                    ELSE 'train'
                END AS split,
                list_contains(
                    list_transform(weighted_tags, lambda tag: split_part(tag, '|', 1)),
                    '{MILITARY_HISTORY_TAG}'
                ) AS military_history,
                strlen(text) AS text_bytes,
                create_timestamp
            FROM read_parquet('{PARQUET_DIR}/*.parquet')
            ORDER BY page_id
        ) TO '{tmp_path}' (FORMAT parquet, COMPRESSION zstd)
    """)

    written = db.execute(f"""
        SELECT count(*), count(DISTINCT page_id), sum(text_bytes) FROM read_parquet('{tmp_path}')
    """).fetchone()
    articles, distinct_pages, text_bytes = int(written[0]), int(written[1]), int(written[2])
    if articles != distinct_pages:
        raise ValueError(f"{articles - distinct_pages} articles share a page_id")
    if (articles, text_bytes) != expected_counts():
        raise ValueError(f"split has {articles} articles / {text_bytes} bytes, conversion says {expected_counts()}")
    os.replace(tmp_path, OUT_PATH)


def print_summary(db):
    rows = db.execute(f"""
        SELECT
            split,
            count(*) AS articles,
            sum(text_bytes) / 1e9 AS gigabytes,
            count_if(military_history) AS military_history_articles,
            coalesce(sum(text_bytes) FILTER (WHERE military_history), 0) / 1e9 AS military_history_gigabytes
        FROM read_parquet('{OUT_PATH}')
        GROUP BY split
        ORDER BY split
    """).fetchall()
    for split, articles, gigabytes, military_articles, military_gigabytes in rows:
        print(
            f"  {split:<8} {articles:>9,} articles, {gigabytes:6.2f} GB; "
            f"Military history {military_articles:>7,} articles, {military_gigabytes:5.2f} GB"
        )


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute(f"SET temp_directory = '{TEMP_DIR}'")
    db.execute("SET memory_limit = '8GB'")

    if OUT_PATH.exists():
        print(f"{OUT_PATH} already written")
    else:
        write_split(db)
    print_summary(db)


if __name__ == "__main__":
    main()
