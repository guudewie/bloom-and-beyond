"""The task text both methods give the model: ShinkaEvolve's system prompt and autoresearch's
PROGRAM.md. Same facts, same wording (T9).

Rules:
- The text is methods/task.md, filled in per arm. Limits and sizes come from scoring/config.json
  and the arm's workloads, so recalibrating the scorer changes the text with it.
- Only what both methods share. Each method adds its own opening (what the model sees, e.g.
  whether it can study the data) and closing (how to submit).
- The starting program is described by the caller, since it is the tuned seed of each arm (T6).

Usage:
  from methods.task import task_text
  task_text("military_history", starting_program="a tuned Bloom filter ..., scores 0.466.")
  uv run python -m methods.task military_history   # print it, with a placeholder seed
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("task.md")
CONFIG = ROOT / "scoring" / "config.json"

DATASETS = {
    "military_history": ("article text from WikiProject Military history, a subset of English "
                         "Wikipedia", "articles"),
    "wikipedia": ("article text from all of English Wikipedia", "articles"),
    "python": ("Python source files from The Stack v3, a subset of its code", "files"),
    "code": ("source files in all programming languages from The Stack v3", "files"),
}


def _rows(dataset: str, workload: str) -> int:
    from os import environ
    data = Path(environ.get("BLOOM_DATA", ROOT / "data"))
    return pq.read_metadata(data / dataset / "queries_250kb" / f"{workload}.parquet").num_rows


def task_text(arm: str, starting_program: str) -> str:
    config = json.loads(CONFIG.read_text())
    spec = config["arms"][arm]
    partitions, budget = spec["training_partitions"], config["budget_bytes"]
    queries = _rows(spec["dataset"], f"{arm}_train")
    examples = [(0, budget)] + [(size, budget - math.ceil(size / partitions))
                                for size in (10 * partitions, 1_000_000)]
    dataset, units = DATASETS[arm]
    return TEMPLATE.read_text().format(
        dataset=dataset, units=units, partitions=partitions, queries=queries,
        starting_program=starting_program.strip(),
        train_seconds=config["train_timeout_seconds"], child_seconds=config["child_timeout_seconds"],
        chunk=config["chunk_partitions"],
        answer_seconds=round(partitions * queries * config["answer_limit_microseconds_per_check"] / 1e6),
        probes=round(_rows(spec["dataset"], f"{arm}_probe"), -2), budget=budget,
        budget_examples="; ".join(f"{'No shared summary' if s == 0 else f'{s:,} bytes'} "
                                  f"leave{'s' if s == 0 else ''} {left:,}" for s, left in examples),
    )


if __name__ == "__main__":
    print(task_text(sys.argv[1] if len(sys.argv) > 1 else "military_history",
                    "<the tuned seed of this arm (T6)>, scores <x>."))
