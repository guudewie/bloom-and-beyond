"""Run a candidate program in its own child processes, and the contract it implements.

The contract:

    train(partitions) -> bytes                   optional: the shared summary, learned once
    build(text, shared) -> bytes                 one partition's summary
    may_contain(summary, query, shared) -> bool  False only if the query cannot occur

`partitions` yields each training partition's text once, as bytes. A program with train() must
take `shared` in build and may_contain. A program without it gets b"" and may leave the argument
out: build(text), may_contain(summary, query).

What a program may rely on:
- The text is valid UTF-8, with a partition's sources joined by a newline.
- Queries are scored at 6, 10 and 16 bytes.
- A summary must never prune a partition that contains the query, whatever the query's length.
  The probes test this from 1 to 32 bytes.
- Queries are whole characters with no NUL, and may contain newlines.
- '%', '_' and backslash in a query are plain bytes, with no wildcards or escaping.

Why child processes: training, building and answering each run in a fresh process, so a global
variable can't carry text from build to may_contain, which keeps the metadata budget real. A
program that hangs or crashes can be killed on its own and scores 0. Pure Python also needs
processes to use more than one core.

How a child works: the parent writes a job file and starts this script on it. The child reads
any partitions itself, runs the program and writes a result file. It doesn't use stdin or stdout,
so a program may print. Each child gets a clean environment and a fixed hash seed, different for
train, build and answer: a program that relies on hash() between those steps is caught as
unsound, and a rerun gives identical results.

The threat model is an LLM's mistakes, not a deliberate attacker. This is not a sandbox: a program
can still read files and write temporary ones. On Modal, cloud/app.py blocks the network and clears
/tmp before answering, so a file cached there while building can't reach may_contain. Each winner's
source is read and any cheating is reported.

The library rule (NumPy and the standard library) is in the task text and is not checked here.
"""
from __future__ import annotations

import importlib.util
import inspect
import pickle
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Iterator

SEPARATOR = b"\n"  # joins a partition's sources, as in pipeline/generate_queries.py
CHUNK_PARTITIONS = 500  # partitions train() reads at a time
HASH_SEEDS = {"train": 1, "build": 2, "answer": 3}


class CandidateError(RuntimeError):
    """The program crashed, timed out or returned something it shouldn't."""


# --- parent side ------------------------------------------------------------------

def _run_child(job: dict, folder: Path, timeout: float):
    name = uuid.uuid4().hex
    job_file, result_file = folder / f"{name}.job", folder / f"{name}.result"
    with job_file.open("wb") as out:
        pickle.dump({**job, "result": str(result_file)}, out)
    mode = job["mode"]
    try:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(job_file)],
                              env={"PYTHONHASHSEED": str(HASH_SEEDS[mode])}, cwd=folder,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CandidateError(f"{mode} did not finish within {timeout:.0f}s") from None
    finally:
        job_file.unlink()
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", "replace").strip()
        raise CandidateError(message[-300:] or f"{mode} exited with code {done.returncode}")
    if not result_file.exists():
        raise CandidateError(f"{mode} exited early with no result")
    with result_file.open("rb") as source:
        result = pickle.load(source)
    result_file.unlink()
    return result


def train(program: Path, directory: Path, ids: list[int], folder: Path, timeout: float) -> bytes:
    """The shared summary, b"" for a program without train()."""
    return _run_child({"mode": "train", "program": str(program), "directory": str(directory), "ids": ids},
                      folder, timeout)


def build(program: Path, shared: bytes, directory: Path, ids: list[int], folder: Path, timeout: float) -> list[bytes]:
    """One summary per partition of a run of ids, in order."""
    read_ids, summaries = _run_child(
        {"mode": "build", "program": str(program), "shared": shared, "directory": str(directory),
         "first": ids[0], "last": ids[-1]}, folder, timeout)
    if read_ids != ids:
        raise RuntimeError(f"read partitions {read_ids[:3]}..., expected {ids[:3]}...")
    return summaries


def answer(program: Path, shared: bytes, summaries: list[bytes], queries: list[bytes], folder: Path,
           timeout: float) -> list[bytes]:
    """One row per summary, with one byte per query: 1 where the query may be present."""
    rows = _run_child({"mode": "answer", "program": str(program), "shared": shared, "summaries": summaries,
                       "queries": queries}, folder, timeout)
    if len(rows) != len(summaries) or any(len(row) != len(queries) for row in rows):
        raise CandidateError("answer returned the wrong number of results")
    return rows


# --- reading partitions, used by the child -----------------------------------------

def read_texts(directory: Path, first: int, last: int) -> tuple[list[int], list[bytes]]:
    """The joined text of every partition with an id from first to last."""
    import pyarrow.parquet as pq

    table = pq.read_table(directory, columns=["partition_id", "text"], use_threads=False,
                          filters=[("partition_id", ">=", first), ("partition_id", "<=", last)])
    sources: dict[int, list[bytes]] = {}
    for partition_id, text in zip(table.column("partition_id").to_pylist(), table.column("text").to_pylist()):
        sources.setdefault(partition_id, []).append(text.encode("utf-8"))
    return list(sources), [SEPARATOR.join(parts) for parts in sources.values()]


def _partitions(directory: str, ids: list[int]) -> Iterator[bytes]:
    for start in range(0, len(ids), CHUNK_PARTITIONS):
        chunk = ids[start:start + CHUNK_PARTITIONS]
        yield from read_texts(Path(directory), chunk[0], chunk[-1])[1]


# --- child side -------------------------------------------------------------------

def _load(program: str):
    spec = importlib.util.spec_from_file_location("candidate", program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _takes_shared(module, name: str, arguments: int) -> bool:
    """Whether module.<name> takes the shared summary; required if the program defines train()."""
    try:
        inspect.signature(getattr(module, name)).bind(*range(arguments))
        return True
    except TypeError:
        if callable(getattr(module, "train", None)):
            raise TypeError(f"the program defines train(), so {name} must take the shared summary "
                            f"as its last argument") from None
        return False


def _bytes(value, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        raise TypeError(f"{name} returned {type(value).__name__}, not bytes")
    return bytes(value)


def _do_train(module, job: dict) -> bytes:
    learn = getattr(module, "train", None)
    return _bytes(learn(_partitions(job["directory"], job["ids"])), "train") if learn else b""


def _do_build(module, job: dict) -> tuple[list[int], list[bytes]]:
    with_shared = _takes_shared(module, "build", 2)
    ids, texts = read_texts(Path(job["directory"]), job["first"], job["last"])
    extra = (job["shared"],) if with_shared else ()
    return ids, [_bytes(module.build(text, *extra), "build") for text in texts]


def _do_answer(module, job: dict) -> list[bytes]:
    extra = (job["shared"],) if _takes_shared(module, "may_contain", 3) else ()
    may_contain, queries = module.may_contain, job["queries"]
    return [bytes(1 if may_contain(summary, query, *extra) else 0 for query in queries)
            for summary in job["summaries"]]


def _main(job_file: str) -> None:
    with open(job_file, "rb") as source:
        job = pickle.load(source)
    module = _load(job["program"])
    result = {"train": _do_train, "build": _do_build, "answer": _do_answer}[job["mode"]](module, job)
    with open(job["result"] + ".tmp", "wb") as out:
        pickle.dump(result, out)
    Path(job["result"] + ".tmp").rename(job["result"])


if __name__ == "__main__":
    try:
        _main(sys.argv[1])
    except Exception as exc:  # one clean line for the parent, not a traceback
        sys.stderr.write(f"{type(exc).__name__}: {exc}")
        sys.exit(1)
