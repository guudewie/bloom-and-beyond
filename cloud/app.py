"""The scorer on Modal: score() for searches and score_heldout() for reported results.

Each score runs scoring/evaluator.py in one fresh container with no network. Files in /tmp are
deleted between building and answering, so a file cached there can't reach may_contain, which keeps
the metadata budget real.

A candidate could still save a file elsewhere, or read the partitions or answer files while running.
The threat model is an LLM's mistakes (see scoring/runner.py), and each winner's source is read.

Only score_heldout() mounts bloom-heldout, so a search can't reach held-out data through score().
Machines differ, so every score records its CPU.

Going over the memory limit kills the whole container, not just the child process. Modal retries it
and then reports an internal failure, which cloud/client.py counts as the program's crash, scoring
0. Modal's own failures look the same.

Deploy from the repo root, since the image is built from its uv.lock:
  uv run modal deploy cloud/app.py
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import modal

app = modal.App("bloom-scoring")

image = (modal.Image.debian_slim(python_version="3.12").uv_sync()
         .env({"BLOOM_DATA": "/data", "BLOOM_HELDOUT": "/heldout", "PYTHONPATH": "/root"})
         .add_local_dir("scoring", "/root/scoring"))

training = modal.Volume.from_name("bloom-training").with_mount_options(read_only=True)
heldout = modal.Volume.from_name("bloom-heldout").with_mount_options(read_only=True)

# Exactly 8 physical cores and 16 GiB. Preemption is rare and a rerun gives the same result.
CONTAINER = dict(image=image, cpu=(8.0, 8.0), memory=(16384, 16384), retries=2, single_use_containers=True,
                 timeout=3600, block_network=True, restrict_modal_access=True)


def _cpu() -> dict:
    """What identifies this machine's CPU. Modal hides its name, so family and model are the type."""
    first = open("/proc/cpuinfo").read().split("\n\n")[0]
    fields = {key.strip(): value.strip() for key, value in
              (line.split(":", 1) for line in first.splitlines() if ":" in line)}
    return {"vendor": fields.get("vendor_id"), "family": fields.get("cpu family"),
            "model": fields.get("model"), "mhz": fields.get("cpu MHz"), "region": os.environ.get("MODAL_REGION")}


def _remove(entry: Path) -> None:
    shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()


def _score(source: bytes, arm: str, split: str) -> dict:
    from scoring import evaluator

    with tempfile.TemporaryDirectory() as temporary:
        program = Path(temporary) / "program.py"
        program.write_bytes(source)

        def clear_tmp(work: Path) -> None:
            """Delete all that train and build left in /tmp, keeping only the scorer's two folders."""
            for entry in Path("/tmp").iterdir():
                if entry not in (work, program.parent):
                    _remove(entry)
            for entry in work.iterdir():
                _remove(entry)

        result = evaluator.score(program, arm, split, before_answering=clear_tmp)
    return {**result, "cpu": _cpu(), "image_id": os.environ.get("MODAL_IMAGE_ID")}


@app.function(**CONTAINER, volumes={"/data": training})
def score(source: bytes, arm: str, split: str = "train") -> dict:
    """Fitness on the training partitions and queries, or the dev sample with split="dev"."""
    if split == "test":
        raise ValueError("held-out scoring goes through score_heldout")
    return _score(source, arm, split)


@app.function(**CONTAINER, volumes={"/data": training, "/heldout": heldout})
def score_heldout(source: bytes, arm: str) -> dict:
    """The reported result: learn on the training partitions, score on the held-out ones."""
    return _score(source, arm, "test")
