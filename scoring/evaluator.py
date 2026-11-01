"""Score a candidate program on one arm: score(program_path, arm, split) -> dict.

Splits:
  train  learn the shared summary on the arm's training partitions, score on them with the
         training workload and check the probe. This is fitness, what searches and tuning use.
  test   learn the shared summary on the same training partitions, score on the arm's held-out
         partitions with the test workload. For reported results only. No probe (it is labelled
         on training partitions) and no size check (the limit is checked on training).
  dev    the arm's dev sample with its own queries and answers, for tests and quick checks.

The program never runs here; scoring/runner.py runs it in child processes. From what comes back
the scorer checks:
  1. budget: each summary is at most 6,250 bytes less its share of the shared summary,
     ceil(shared bytes / the arm's training partitions). Then the total on training is exactly
     partitions x 6,250 bytes, and storing a fact in the shared summary costs as much as in a
     partition's own summary, so memorising doesn't pay. The program's source isn't charged;
     its size is returned as program_bytes. The charge's divisor doesn't change on held-out.
  2. soundness: no partition containing a query is pruned, in the workload or the probe.
  3. speed: answering uses at most 12 microseconds of CPU per check (one query against one
     partition). A check should not cost more than the scan it saves on average: scanning
     250 KB at about 10 GB/s takes 25 us, and about 44% of partitions are pruned, so about 11 us.

A program that breaks any of these, crashes or times out has fitness 0. Otherwise its fitness is
the share of the pruning potential it reaches, averaged over the queries.

One score() call at a time per process, since CPU time is read from RUSAGE_CHILDREN.

The data is read from BLOOM_DATA, by default data/ in this repo (a git worktree has none).

Usage, from the repo root:
  uv run python -m scoring.evaluator program.py military_history [--split train]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scoring import runner

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
DATA = Path(os.environ.get("BLOOM_DATA", HERE.parent / "data"))

ARMS = CONFIG["arms"]
BUDGET_BYTES = CONFIG["budget_bytes"]
ANSWER_LIMIT_US = CONFIG["answer_limit_microseconds_per_check"]
CHILD_TIMEOUT_S = CONFIG["child_timeout_seconds"]
TRAIN_TIMEOUT_S = CONFIG["train_timeout_seconds"]
WORKERS = CONFIG["workers"]
CHUNK = CONFIG["chunk_partitions"]
LENGTHS = (6, 10, 16)
GROUPS = ("absent", "rare", "medium", "common")


# --- reading the data ------------------------------------------------------------

def query_folder(arm: str, split: str) -> Path:
    return DATA / ARMS[arm]["dataset"] / ("queries_dev" if split == "dev" else "queries_250kb")


def read_manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text())


def sha256_of(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_queries(folder: Path, name: str) -> list[dict]:
    """A workload or probe, after checking it against its manifest: workloads are frozen."""
    path = folder / f"{name}.parquet"
    if sha256_of(path) != read_manifest(folder)["files"][path.name]:
        raise RuntimeError(f"{path} doesn't match the checksum in its manifest")
    return pq.read_table(path).to_pylist()


def partition_ids(root: Path, partition_set: str) -> list[int]:
    return pq.read_table(root / "boundaries" / f"{partition_set}.parquet",
                         columns=["partition_id"]).column("partition_id").to_pylist()


def contains_matrix(queries: list[dict], ids: list[int]) -> np.ndarray:
    """A boolean matrix (partitions x queries): True where the partition contains the query."""
    row_of = {partition_id: row for row, partition_id in enumerate(ids)}
    contains = np.zeros((len(ids), len(queries)), dtype=bool)
    for column, query in enumerate(queries):
        rows = [row_of[hit] for hit in query["partition_ids"] if hit in row_of]
        contains[rows, column] = True
    return contains


# --- driving the children ---------------------------------------------------------

def build_all(program: Path, shared: bytes, directory: Path, ids: list[int], folder: Path) -> list[bytes]:
    """Every partition's summary, in the order of ids."""
    chunks = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)]
    with ThreadPoolExecutor(WORKERS) as pool:
        built = pool.map(lambda chunk: runner.build(program, shared, directory, chunk, folder, CHILD_TIMEOUT_S), chunks)
        return [summary for summaries in built for summary in summaries]


def answer_all(program: Path, shared: bytes, summaries: list[bytes], patterns: list[bytes], folder: Path) -> np.ndarray:
    """A boolean matrix (partitions x queries): True where the partition has to be scanned."""
    groups = [summaries[i:i + CHUNK] for i in range(0, len(summaries), CHUNK)]
    with ThreadPoolExecutor(WORKERS) as pool:
        answered = pool.map(lambda group: runner.answer(program, shared, group, patterns, folder, CHILD_TIMEOUT_S), groups)
        rows = [row for chunk in answered for row in chunk]
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(summaries), len(patterns)).astype(bool)


def children_cpu_seconds() -> float:
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime + used.ru_stime


# --- the score --------------------------------------------------------------------

def measure(scanned: np.ndarray, contains: np.ndarray, queries: list[dict]) -> dict:
    """The share of the potential reached, and pruning per query length and selectivity group."""
    total = scanned.shape[0]
    pruned = total - scanned.sum(axis=0)
    prunable = total - contains.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(prunable > 0, pruned / np.maximum(prunable, 1), np.nan)
    cells = {}
    for length in LENGTHS:
        for group in GROUPS:
            take = [i for i, q in enumerate(queries) if q["length_bytes"] == length and q["selectivity_group"] == group]
            cells[f"{length}/{group}"] = {
                "queries": len(take),
                "pruning_ratio": float(np.mean(pruned[take] / total)),
                "potential_share": float(np.nanmean(share[take])),
                "pruning_potential": float(np.mean(prunable[take] / total)),
            }
    return {"potential_share": float(np.nanmean(share)), "pruning_ratio": float(np.mean(pruned / total)), "cells": cells}


def score(program_path: str | Path, arm: str, split: str = "train") -> dict:
    """The metrics of one program on one arm. A broken program gives fitness 0, not an exception."""
    if split not in ("train", "test", "dev"):
        raise ValueError(f"unknown split {split!r}")
    program = Path(program_path).resolve()
    started = time.time()
    folder = query_folder(arm, split)
    manifest = read_manifest(folder)
    root = folder.parent / "partitions_250kb"
    training_set = manifest["partition_sets"][f"{arm}_train"]
    scored_set = manifest["partition_sets"][f"{arm}_{'test' if split == 'test' else 'train'}"]
    queries = read_queries(folder, f"{arm}_{'test' if split == 'test' else 'train'}")
    ids = partition_ids(root, scored_set)
    check_probe = split != "test"
    spread = ARMS[arm]["training_partitions"]

    result = {
        "arm": arm, "split": split, "partition_set": scored_set, "partitions": len(ids),
        "fitness": 0.0, "sound": False, "error": None, "potential_share": 0.0, "pruning_ratio": 0.0,
        "violations": None, "probe_violations": None, "probe_partitions": None, "probe_queries": None,
        "over_budget": False, "over_answer_limit": False,
        "program_bytes": program.stat().st_size, "shared_summary_bytes": None, "shared_sha256": None,
        "shared_charge_bytes": None, "summary_budget_bytes": None, "largest_summary_bytes": None,
        "checks": len(ids) * len(queries), "answer_cpu_seconds": None, "train_seconds": None,
        "cells": None, "config": CONFIG,
    }

    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        try:
            training_ids = partition_ids(root, training_set)
            shared = runner.train(program, root / training_set, training_ids, work, TRAIN_TIMEOUT_S)
            result["train_seconds"] = round(time.time() - started, 1)
            charge = math.ceil(len(shared) / spread)
            budget = BUDGET_BYTES - charge
            result.update(shared_summary_bytes=len(shared), shared_sha256=hashlib.sha256(shared).hexdigest(),
                          shared_charge_bytes=charge, summary_budget_bytes=budget)
            if split != "test" and budget < 0:
                result.update(over_budget=True, error=f"the shared summary charges {charge:,} bytes per partition, "
                                                      f"more than the {BUDGET_BYTES:,}-byte budget")
                return _finish(result, started)

            summaries = build_all(program, shared, root / scored_set, ids, work)
            largest = max(map(len, summaries), default=0)
            result["largest_summary_bytes"] = largest
            if split != "test" and largest > budget:
                result.update(over_budget=True, error=f"a summary is {largest:,} bytes, over the {budget:,}-byte budget "
                                                      f"({BUDGET_BYTES:,} less {charge:,} for the shared summary)")
                return _finish(result, started)

            patterns = [q["pattern"].encode("utf-8") for q in queries]
            before = children_cpu_seconds()
            scanned = answer_all(program, shared, summaries, patterns, work)
            answer_seconds = children_cpu_seconds() - before
            contains = contains_matrix(queries, ids)
            violations = int(np.count_nonzero(contains & ~scanned))

            probe_violations = 0
            if check_probe:
                probe_violations, probe_queries = _check_probe(program, shared, arm, folder, manifest, ids, summaries, work)
                result.update(probe_partitions=len(manifest["probe_partitions"][f"{arm}_probe"]), probe_queries=probe_queries)
        except runner.CandidateError as exc:
            result["error"] = str(exc)
            return _finish(result, started)

    measured = measure(scanned, contains, queries)
    over_limit = answer_seconds > ANSWER_LIMIT_US * 1e-6 * len(ids) * len(queries)
    sound = violations == 0 and probe_violations == 0
    result.update(measured, violations=violations, probe_violations=probe_violations, sound=sound,
                  over_answer_limit=over_limit, answer_cpu_seconds=round(answer_seconds, 1),
                  fitness=measured["potential_share"] if sound and not over_limit else 0.0)
    return _finish(result, started)


def _check_probe(program: Path, shared: bytes, arm: str, folder: Path, manifest: dict, ids: list[int],
                 summaries: list[bytes], work: Path) -> tuple[int, int]:
    """Wrongly pruned partitions on the probe, reusing the summaries built, and the probe's size."""
    probe = read_queries(folder, f"{arm}_probe")
    probe_ids = manifest["probe_partitions"][f"{arm}_probe"]
    row_of = {partition_id: row for row, partition_id in enumerate(ids)}
    chosen = [summaries[row_of[partition_id]] for partition_id in probe_ids]
    scanned = answer_all(program, shared, chosen, [q["pattern"].encode("utf-8") for q in probe], work)
    return int(np.count_nonzero(contains_matrix(probe, probe_ids) & ~scanned)), len(probe)


def _finish(result: dict, started: float) -> dict:
    result["seconds"] = round(time.time() - started, 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("arm", choices=sorted(ARMS))
    parser.add_argument("--split", default="train", choices=("train", "test", "dev"))
    args = parser.parse_args()
    result = score(args.program, args.arm, args.split)
    print(json.dumps({key: value for key, value in result.items() if key not in ("cells", "config")}, indent=1))


if __name__ == "__main__":
    main()
