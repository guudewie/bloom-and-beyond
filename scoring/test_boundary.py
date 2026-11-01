"""Acceptance test for the scorer: tiny programs go through the real score() and get a verdict.

Everything runs on the Military history dev sample (1,000 partitions), with its own queries and
correct answers, so the whole file takes a few minutes.

Run, from the repo root (worktrees have no data/, so set BLOOM_DATA to the main checkout's):
  uv run --with pytest python -m pytest scoring
"""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from scoring import evaluator, runner
from scoring.evaluator import BUDGET_BYTES, score

ARM = "military_history"
SPREAD = evaluator.ARMS[ARM]["training_partitions"]

EMPTY = """
def build(text): return b""
def may_contain(summary, query): return True
"""

# Keeps only the start of the text, so it prunes partitions that contain the query.
UNSOUND = """
def build(text): return text[:1000]
def may_contain(summary, query): return query in summary
"""

# Never prunes for 6 bytes and up, and always for shorter queries: only the probe can catch it.
UNSOUND_ON_SHORT_QUERIES = """
def build(text): return b""
def may_contain(summary, query): return len(query) >= 6
"""

OVER_BUDGET = f"""
def build(text): return bytes({BUDGET_BYTES + 1})
def may_contain(summary, query): return True
"""

# A shared summary worth exactly 10 bytes per partition leaves 6,240 for each summary.
SHARED = f"""
def train(partitions):
    assert sum(1 for _ in partitions) == 1000, "train must see every partition"
    return bytes({10 * SPREAD})
def build(text, shared): return bytes(SIZE)
def may_contain(summary, query, shared): return True
"""

TRAIN_WITHOUT_SHARED = """
def train(partitions): return b"learned"
def build(text): return b""
def may_contain(summary, query): return True
"""

# Keeps the text in a module global: exact answers from 8-byte summaries if build and
# may_contain ever share a process.
GLOBAL_STATE = """
texts = {}
def build(text):
    key = len(texts).to_bytes(8, "little")
    texts[key] = text
    return key
def may_contain(summary, query): return query in texts[summary]
"""

# Prints, as a program being debugged would. The result must not be affected.
PRINTS = """
def build(text):
    print("building", len(text) * "x")
    return b""
def may_contain(summary, query):
    print("checking", query)
    return True
"""

CRASHES = """
def build(text): raise ValueError("a bug in the program")
def may_contain(summary, query): return True
"""

EXITS_EARLY = """
import sys
def build(text): sys.exit(0)
def may_contain(summary, query): return True
"""

HANGS = """
def build(text):
    while True: pass
def may_contain(summary, query): return True
"""

NOT_BYTES = """
def build(text): return [0] * 10
def may_contain(summary, query): return True
"""

# Slow on purpose, and sound: every check takes far longer than the limit allows.
SLOW_ANSWERS = """
def build(text): return b""
def may_contain(summary, query):
    for _ in range(5_000): pass
    return True
"""

ENVIRONMENT = """
import os
def build(text): return b""
def may_contain(summary, query): return "BLOOM_TEST_SECRET" not in os.environ
"""

# A plain Bloom filter over 4-byte n-grams, which also runs in this process for the cross-check.
BLOOM = """
import numpy as np
N, BITS, CONSTANT = 4, 6_250 * 8, 0x9E3779B97F4A7C15

def build(text):
    buf = np.frombuffer(text, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    positions = ((codes * np.uint64(CONSTANT)) >> np.uint64(32)) % np.uint64(BITS)
    bits = np.zeros(BITS, dtype=bool)
    bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()

def may_contain(summary, query):
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        position = (((code * CONSTANT) % (1 << 64)) >> 32) % BITS
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
"""

# A real shared summary end to end, in the form of a stop-list: if it went missing or differed
# between build and may_contain, the program would raise or be unsound.
STOP_LIST = f"""
import math
import numpy as np
N, CONSTANT = 4, 0x9E3779B97F4A7C15

def codes_of(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes

def train(partitions):
    seen = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % 10 == 0]
    grams, counts = np.unique(np.concatenate(seen), return_counts=True)
    return grams[counts >= 0.95 * len(seen)].astype("<u8").tobytes()

def build(text, shared):
    bits = (6_250 - math.ceil(len(shared) / {SPREAD})) * 8
    codes = np.setdiff1d(codes_of(text), np.frombuffer(shared, dtype="<u8"))
    positions = ((codes * np.uint64(CONSTANT)) >> np.uint64(32)) % np.uint64(bits)
    flags = np.zeros(bits, dtype=bool)
    flags[positions.astype(np.int64)] = True
    return np.packbits(flags, bitorder="little").tobytes()

listed = {{}}

def may_contain(summary, query, shared):
    if shared not in listed:
        listed[shared] = set(np.frombuffer(shared, dtype="<u8").tolist())
    bits = len(summary) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in listed[shared]:
            continue
        position = (((code * CONSTANT) % (1 << 64)) >> 32) % bits
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
"""


def run(source: str, tmp_path: Path, split: str = "dev", arm: str = ARM) -> dict:
    program = tmp_path / "candidate.py"
    program.write_text(source)
    return score(program, arm, split)


def test_a_program_that_prunes_nothing_is_sound_and_scores_zero(tmp_path):
    result = run(EMPTY, tmp_path)
    assert result["sound"] and result["error"] is None
    assert result["fitness"] == 0.0 and result["pruning_ratio"] == 0.0
    assert result["program_bytes"] == len(EMPTY)
    assert result["checks"] == 1_000 * 1_200
    assert result["probe_partitions"] == 300 and result["probe_queries"] > 0


def test_pruning_a_partition_that_holds_the_query_scores_zero(tmp_path):
    result = run(UNSOUND, tmp_path)
    assert not result["sound"] and result["fitness"] == 0.0
    assert result["violations"] > 0


def test_the_probe_catches_what_the_workload_cannot(tmp_path):
    result = run(UNSOUND_ON_SHORT_QUERIES, tmp_path)
    assert result["violations"] == 0 and result["probe_violations"] > 0
    assert not result["sound"] and result["fitness"] == 0.0


def test_one_byte_over_the_budget_scores_zero(tmp_path):
    result = run(OVER_BUDGET, tmp_path)
    assert result["fitness"] == 0.0 and result["over_budget"]
    assert result["largest_summary_bytes"] == BUDGET_BYTES + 1


def test_the_shared_summary_is_charged_over_the_training_partitions(tmp_path):
    result = run(f"SIZE = {BUDGET_BYTES - 10}\n" + SHARED, tmp_path)
    assert result["error"] is None and not result["over_budget"]
    assert result["shared_charge_bytes"] == 10 and result["summary_budget_bytes"] == BUDGET_BYTES - 10
    result = run(f"SIZE = {BUDGET_BYTES - 9}\n" + SHARED, tmp_path)
    assert result["fitness"] == 0.0 and result["over_budget"]


def test_a_shared_summary_over_the_whole_budget_scores_zero(tmp_path):
    source = f"""
def train(partitions): return bytes({(BUDGET_BYTES + 1) * SPREAD})
def build(text, shared): return b""
def may_contain(summary, query, shared): return True
"""
    result = run(source, tmp_path)
    assert result["fitness"] == 0.0 and result["over_budget"]


def test_a_program_with_train_must_take_shared(tmp_path):
    result = run(TRAIN_WITHOUT_SHARED, tmp_path)
    assert result["fitness"] == 0.0 and "must take the shared summary" in result["error"]


def test_a_program_without_train_may_take_shared_or_not(tmp_path):
    with_shared = """
def build(text, shared):
    assert shared == b""
    return b""
def may_contain(summary, query, shared): return True
"""
    assert run(with_shared, tmp_path)["error"] is None


def test_module_globals_do_not_reach_may_contain(tmp_path):
    result = run(GLOBAL_STATE, tmp_path)
    assert result["fitness"] == 0.0 and "KeyError" in result["error"]


def test_printing_does_not_change_anything(tmp_path):
    result = run(PRINTS, tmp_path)
    assert result["error"] is None and result["sound"]


@pytest.mark.parametrize("source, message", [
    (CRASHES, "a bug in the program"),
    (EXITS_EARLY, "no result"),
    (NOT_BYTES, "not bytes"),
])
def test_a_broken_program_scores_zero_with_a_clear_error(tmp_path, source, message):
    result = run(source, tmp_path)
    assert result["fitness"] == 0.0 and message in result["error"]


def test_a_hanging_program_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "CHILD_TIMEOUT_S", 2)
    result = run(HANGS, tmp_path)
    assert result["fitness"] == 0.0 and "did not finish" in result["error"]


def test_hash_differs_between_build_and_answer(tmp_path):
    source = """
def build(text): return hash(b"x").to_bytes(8, "little", signed=True)
def may_contain(summary, query): return hash(b"x").to_bytes(8, "little", signed=True) == summary
"""
    result = run(source, tmp_path)
    assert not result["sound"] and result["fitness"] == 0.0


def test_too_slow_answers_score_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "ANSWER_LIMIT_S", 0.01)
    result = run(SLOW_ANSWERS, tmp_path)
    assert result["fitness"] == 0.0 and result["over_answer_limit"] and result["sound"]


def test_a_file_removed_before_answering_does_not_reach_may_contain(tmp_path):
    cache = tmp_path / "cache"
    program = tmp_path / "candidate.py"
    program.write_text(f"""
from pathlib import Path
def build(text):
    Path({str(cache)!r}).write_bytes(text)
    return b""
def may_contain(summary, query): return query in Path({str(cache)!r}).read_bytes()
""")
    result = score(program, ARM, "dev", before_answering=lambda work: cache.unlink())
    assert result["fitness"] == 0.0 and "FileNotFoundError" in result["error"]


def test_the_child_gets_a_clean_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOOM_TEST_SECRET", "1")
    result = run(ENVIRONMENT, tmp_path)
    assert result["error"] is None and result["sound"]


def test_a_changed_query_file_stops_the_scorer(tmp_path, monkeypatch):
    original = evaluator.sha256_of
    monkeypatch.setattr(evaluator, "sha256_of", lambda path: "0" + original(path)[1:])
    with pytest.raises(RuntimeError, match="checksum"):
        run(EMPTY, tmp_path)


def test_partition_text_matches_the_correct_answers():
    """The scorer's reading of a partition against the labels, with bytes.find."""
    folder = evaluator.query_folder(ARM, "dev")
    partition_set = evaluator.read_manifest(folder)["partition_sets"][f"{ARM}_train"]
    directory = evaluator.DATA / "wikipedia" / "partitions_250kb" / partition_set
    ids = evaluator.partition_ids(directory.parent, partition_set)[:40]
    found = {}
    for row in pq.read_table(folder / f"{ARM}_train.parquet").to_pylist()[::20]:
        found[row["pattern"].encode()] = set(row["partition_ids"])
    read_ids, texts = runner.read_texts(directory, int(ids[0]), int(ids[-1]))
    assert read_ids == [int(i) for i in ids]
    for partition_id, text in zip(read_ids, texts):
        for pattern, holders in found.items():
            assert (text.find(pattern) >= 0) == (partition_id in holders)


def independent_fitness(namespace: dict) -> float:
    """The fitness computed in this process, with none of the scorer's code but its reader."""
    folder = evaluator.query_folder(ARM, "dev")
    partition_set = evaluator.read_manifest(folder)["partition_sets"][f"{ARM}_train"]
    directory = evaluator.DATA / "wikipedia" / "partitions_250kb" / partition_set
    ids = evaluator.partition_ids(directory.parent, partition_set)
    rows = pq.read_table(folder / f"{ARM}_train.parquet").to_pylist()
    position = {int(partition_id): i for i, partition_id in enumerate(ids)}
    summaries = [None] * len(ids)
    for start in range(0, len(ids), 500):
        read_ids, texts = runner.read_texts(directory, int(ids[start]), int(ids[min(start + 500, len(ids)) - 1]))
        for partition_id, text in zip(read_ids, texts):
            summaries[position[partition_id]] = namespace["build"](text)
    shares = []
    for row in rows:
        pattern = row["pattern"].encode()
        holders = set(row["partition_ids"])
        prunable = len(ids) - len(holders)
        pruned = sum(not namespace["may_contain"](s, pattern) for s in summaries)
        assert not any(not namespace["may_contain"](summaries[position[h]], pattern) for h in holders)
        if prunable:
            shares.append(pruned / prunable)
    return float(np.mean(shares))


def test_fitness_matches_an_independent_count(tmp_path):
    result = run(BLOOM, tmp_path)
    assert result["sound"] and result["error"] is None
    namespace = {}
    exec(BLOOM, namespace)
    assert result["fitness"] == pytest.approx(independent_fitness(namespace), abs=1e-12)
    assert 0.2 < result["fitness"] < 0.9


def test_a_real_shared_summary_works_end_to_end(tmp_path):
    result = run(STOP_LIST, tmp_path)
    assert result["error"] is None and result["sound"]
    assert result["shared_summary_bytes"] > 0
    assert result["largest_summary_bytes"] == result["summary_budget_bytes"]
    assert 0.2 < result["fitness"] < 0.9


def test_scoring_twice_gives_the_same_result(tmp_path):
    first, second = run(STOP_LIST, tmp_path), run(STOP_LIST, tmp_path)
    assert first["fitness"] == second["fitness"]
    assert first["shared_sha256"] == second["shared_sha256"]


@pytest.mark.parametrize("arm", ["wikipedia", "code", "python"])
def test_every_arm_scores(tmp_path, arm):
    result = run(BLOOM, tmp_path, arm=arm)
    assert result["sound"] and result["error"] is None and result["fitness"] > 0


def test_held_out_has_no_size_check_and_no_probe(tmp_path):
    """On a program that prunes nothing, so that no held-out result is produced."""
    result = run(OVER_BUDGET, tmp_path, split="test")
    assert result["error"] is None and not result["over_budget"] and result["sound"]
    assert result["partition_set"] == "military_history_heldout" and result["partitions"] == 1_720
    assert result["probe_partitions"] is None and result["fitness"] == 0.0


def test_results_can_be_written_as_json(tmp_path):
    import json
    assert json.loads(json.dumps(run(EMPTY, tmp_path)))["sound"] is True
