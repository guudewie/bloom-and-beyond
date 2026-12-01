"""Count the distinct byte n-grams per partition of each arm, for Figure 6.1.

Reads the dev samples (1,000 training partitions per arm) and writes percentiles per n-gram length
to `analysis/ngrams.json`, so the figure can be redrawn without the data.

Usage:
    BLOOM_DATA=/path/to/data uv run python -m analysis.ngrams           # data defaults to <repo>/data
    BLOOM_DATA=/path/to/data uv run python -m analysis.ngrams --force   # recount
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "ngrams.json"
DATA = Path(os.environ.get("BLOOM_DATA", ROOT / "data"))
SAMPLES = {
    "military_history": ("wikipedia", "dev_military_history"),
    "wikipedia": ("wikipedia", "dev_wikipedia"),
    "python": ("theStack", "dev_python"),
    "code": ("theStack", "dev_code"),
}
NS = (2, 3, 4, 5, 6, 8, 10, 12, 16)
PERCENTILES = (10, 25, 50, 75, 90)
SEPARATOR = b"\n"  # joins a partition's sources, as the scorer does (scoring/runner.py)
CHECKED = 3  # partitions per arm recounted with a plain set, as an independent check


def distinct(text: bytes) -> list[int]:
    """Distinct n-grams of one partition for every n in NS, counted exactly."""
    a = np.frombuffer(text, dtype=np.uint8)
    out = []
    for n in NS:
        windows = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(a, n))
        out.append(int(np.unique(windows.view(np.dtype((np.void, n))).ravel()).size))
    return out


def distinct_plain(text: bytes) -> list[int]:
    return [len({text[i:i + n] for i in range(len(text) - n + 1)}) for n in NS]


def partitions(arm: str) -> list[bytes]:
    dataset, sample = SAMPLES[arm]
    folder = DATA / dataset / "partitions_250kb" / sample
    files = sorted(folder.glob("part-*.parquet"))
    if not files:
        raise SystemExit(f"no partitions in {folder}; set BLOOM_DATA")
    parts: dict[int, list[bytes]] = {}
    for f in files:
        t = pq.read_table(f, columns=["partition_id", "text"]).to_pydict()
        for pid, text in zip(t["partition_id"], t["text"]):
            parts.setdefault(pid, []).append(text.encode("utf-8"))
    return [SEPARATOR.join(parts[p]) for p in sorted(parts)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force", action="store_true", help="count again although the output exists")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    if OUT.exists() and not a.force:
        print(f"{OUT} exists; --force to count again")
        return
    res = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ns": list(NS),
           "percentiles": list(PERCENTILES), "arms": {}}
    with Pool(a.workers) as pool:
        for arm in SAMPLES:
            texts = partitions(arm)
            counts = np.array(pool.map(distinct, texts, chunksize=8))
            for i in range(CHECKED):
                plain = distinct_plain(texts[i])
                if plain != counts[i].tolist():
                    raise SystemExit(f"{arm} partition {i}: {counts[i].tolist()} against {plain}")
            res["arms"][arm] = {
                "sample": SAMPLES[arm][1], "partitions": len(texts),
                "text_bytes": int(sum(len(t) for t in texts)),
                "distinct": {str(n): np.percentile(counts[:, k], PERCENTILES).tolist() for k, n in enumerate(NS)},
            }
            print(arm, len(texts), "partitions, median", dict(zip(NS, np.median(counts, axis=0).astype(int).tolist())),
                  flush=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    tmp.rename(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
