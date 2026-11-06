"""The task text both methods give the model: ShinkaEvolve's system prompt and Claude Code's
brief (CLAUDE.md). Same facts, same wording (T9).

Rules:
- The text is methods/task.md, filled in per arm. Limits and sizes come from scoring/config.json
  and the arm's workloads, so recalibrating the scorer changes the text with it.
- Only what both methods share. Each method adds its own opening (what the model sees, e.g.
  whether it can study the data) and closing (how to submit).
- starting_program(arm) describes the arm's tuned seed, from baselines/tuned.json and its grid scores (T6).
  The pilot's first run without the last sentence spent its calls retuning settings the grid had settled.

Usage:
  from methods.task import starting_program, task_text
  task_text("military_history", starting_program("military_history"))
  uv run python -m methods.task military_history   # print it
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


def starting_program(arm: str) -> str:
    from baselines.grid_search import SCORES, TUNED

    tuned = json.loads(TUNED.read_text())[arm]
    n, k, threshold = tuned["n"], tuned["k"], tuned["threshold"]
    rows = map(json.loads, (SCORES / f"{arm}.jsonl").read_text().splitlines())
    cells = next(r for r in rows if (r["n"], r["k"], r["threshold"]) == (n, k, threshold))["cells"]

    def skipped(group: str) -> str:
        shares = [100 * cells[f"{length}/{group}"]["potential_share"] for length in (6, 10, 16)]
        return f"{min(shares):.0f}-{max(shares):.0f}%"

    hashes = "one hash function" if k == 1 else f"{k} hash functions"
    what = (f"a Bloom filter over {n}-grams with {hashes} and no stop-list" if threshold is None else
            f"a Bloom filter over {n}-grams with {hashes} that leaves out the {n}-grams found in at least "
            f"{threshold:.0%} of partitions (a stop-list that train() learns and returns as the shared summary)")
    return (f"{what}, scores {tuned['fitness']:.3f}. Of the partitions it could skip, it skips {skipped('absent')} "
            f"for absent queries and {skipped('common')} for common ones. Retuning these settings will not beat it.")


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
        answer_seconds=config["answer_limit_core_seconds"],
        probes=round(_rows(spec["dataset"], f"{arm}_probe"), -2), budget=budget,
        budget_examples="; ".join(f"{'No shared summary' if s == 0 else f'{s:,} bytes'} "
                                  f"leave{'s' if s == 0 else ''} {left:,}" for s, left in examples),
    )


if __name__ == "__main__":
    arm = sys.argv[1] if len(sys.argv) > 1 else "military_history"
    print(task_text(arm, starting_program(arm)))
