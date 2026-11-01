"""Acceptance test on Modal: programs go through the deployed scorer on the Military history dev sample.

It costs money, a few cents per run, so `pytest scoring` doesn't collect it.

Run, from the repo root, after `uv run python cloud/upload.py` and `uv run modal deploy cloud/app.py`:
  uv run --with pytest python -m pytest cloud
"""
import modal
import pytest

from cloud.client import APP, score
from scoring import evaluator

ARM = "military_history"

SOUND = """
def build(text): return b""
def may_contain(summary, query): return True
"""

# Caches the text in a file while building, for exact answers from empty summaries.
CACHE_IN_A_FILE = """
import hashlib
from pathlib import Path

def build(text):
    key = hashlib.sha256(text).hexdigest()
    Path("/tmp/cache_" + key).write_bytes(text)
    return key.encode()

def may_contain(summary, query):
    return query in Path("/tmp/cache_" + summary.decode()).read_bytes()
"""

# Tries the network while building and while answering; a connection crashes the program.
NO_NETWORK = """
import socket

checked = False

def try_the_network():
    global checked
    if not checked:
        checked = True
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=3).close()
        except OSError:
            return
        raise AssertionError("the network is reachable")

def build(text):
    try_the_network()
    return b""

def may_contain(summary, query):
    try_the_network()
    return True
"""

OVER_MEMORY = """
def build(text):
    held = bytearray(20 * 2**30)
    held[::4096] = b"x" * len(held[::4096])
    return b""

def may_contain(summary, query): return True
"""


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    folder = tmp_path_factory.mktemp("programs")

    def write(source: str):
        path = folder / f"{abs(hash(source))}.py"
        path.write_text(source)
        return path

    return write


def test_a_sound_program_scores_and_records_its_machine(program):
    result = score(program(SOUND), ARM, "dev")
    assert result["sound"] and result["error"] is None
    assert set(result["cpu_seconds"]) == {"train", "build", "answer", "probe"}
    assert all(seconds is not None for seconds in result["cpu_seconds"].values())
    assert result["cpu"]["family"] and result["cpu"]["model"]
    assert result["config"]["answer_limit_core_seconds"] == evaluator.ANSWER_LIMIT_S


def test_a_file_in_tmp_does_not_reach_answering(program):
    result = score(program(CACHE_IN_A_FILE), ARM, "dev")
    assert result["fitness"] == 0.0 and "FileNotFoundError" in result["error"]


def test_there_is_no_network(program):
    result = score(program(NO_NETWORK), ARM, "dev")
    assert result["error"] is None and result["sound"]


def test_going_over_the_memory_limit_scores_zero(program):
    result = score(program(OVER_MEMORY), ARM, "dev")
    assert result["fitness"] == 0.0 and result["container_died"]


def test_held_out_scoring_runs(program):
    """A program that prunes nothing, so this says nothing about any candidate's held-out result."""
    result = score(program(SOUND), ARM, "test")
    assert result["error"] is None and result["sound"] and result["fitness"] == 0.0
    assert result["partition_set"] == "military_history_heldout" and result["probe_queries"] is None


def test_score_refuses_held_out(program):
    with pytest.raises(Exception, match="score_heldout"):
        modal.Function.from_name(APP, "score").remote(program(SOUND).read_bytes(), ARM, "test")
