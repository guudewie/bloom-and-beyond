"""Check both filters against plain-Python versions that share no code with them, and the
grid's rules.

Usage, from the repo root: uv run python -m pytest baselines
"""
import json
import math
import random
import types

import numpy as np
import pytest

from baselines import grid_search

CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)
TEXT = ("The Battle of Hastings was fought in 1066. Größe, 東京, 🙂!\n"
        "def f(x):\n    return x % 2  # 100%_done\\n\r\n").encode() * 40
SHORT_TEXTS = [b"", b"a", b"abc", b"abcd", "🙂".encode()]


def load(source: str):
    module = types.ModuleType("program")
    exec(source, module.__dict__)
    return module


def plain(n=4, k=1):
    return load(grid_search.program_source("wikipedia", n, k, None))


def with_list(n=4, k=1, threshold=0.5, arm="wikipedia"):
    return load(grid_search.program_source(arm, n, k, threshold))


def grams_of(data: bytes, n: int) -> set:
    return {data[i:i + n] for i in range(len(data) - n + 1)}


def reference_positions(gram: bytes, k: int, bits: int) -> list:
    code = int.from_bytes(gram, "little")
    return [((code * c) % 2 ** 64 >> 32) % bits for c in CONSTANTS[:k]]


def reference_build(text: bytes, n: int, k: int, stop=frozenset(), partitions=6_926) -> bytes:
    bits = (6_250 - math.ceil(8 * len(stop) / partitions)) * 8
    filter_ = bytearray(bits // 8)
    for gram in grams_of(text, n) - set(stop):
        for p in reference_positions(gram, k, bits):
            filter_[p // 8] |= 1 << (p % 8)
    return bytes(filter_)


def reference_may_contain(summary: bytes, query: bytes, n: int, k: int, stop=frozenset()) -> bool:
    bits = len(summary) * 8
    return all(summary[p // 8] >> (p % 8) & 1
               for gram in grams_of(query, n) - set(stop) for p in reference_positions(gram, k, bits))


def reference_stop_list(texts: list, n: int, threshold: float) -> list:
    sampled = texts[::10]
    counts = {}
    for text in sampled:
        for gram in grams_of(text, n):
            counts[gram] = counts.get(gram, 0) + 1
    listed = [g for g, c in counts.items() if c >= math.ceil(threshold * len(sampled))]
    return sorted(listed, key=lambda g: int.from_bytes(g, "little"))


QUERIES = [b"Battle of", "東京, 🙂".encode(), b"100%_done", b"x", b"not in here at all"]
# Only every 10th text is sampled, and only those hold " sampled". The last alone holds "only here".
TEXTS = [TEXT + (b" sampled n-grams" if i % 10 == 0 else b" skipped n-grams") for i in range(20)]
TEXTS.append(TEXT[:400] + b" sampled n-grams, only here")


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_plain_filter_matches_the_reference(n, k):
    module = plain(n, k)
    for text in [TEXT, *SHORT_TEXTS]:
        summary = module.build(text)
        assert summary == reference_build(text, n, k)
        for query in QUERIES:
            assert module.may_contain(summary, query) == reference_may_contain(summary, query, n, k)


@pytest.mark.parametrize("n,k,threshold", [(3, 2, 0.5), (4, 1, 0.8), (4, 2, 0.95), (5, 3, 0.99), (6, 1, 0.7)])
def test_stop_list_filter_matches_the_reference(n, k, threshold):
    module = with_list(n, k, threshold)
    shared = module.train(iter(TEXTS))
    stop = reference_stop_list(TEXTS, n, threshold)
    assert stop, "the test needs a list that isn't empty"
    assert shared == b"".join(gram.ljust(8, b"\0") for gram in stop)
    for text in [TEXT, *SHORT_TEXTS]:
        summary = module.build(text, shared)
        assert summary == reference_build(text, n, k, stop)
        for query in QUERIES:
            assert module.may_contain(summary, query, shared) == reference_may_contain(summary, query, n, k, stop)


@pytest.mark.parametrize("n,k,threshold", [(2, 1, None), (4, 1, None), (4, 1, 0.95), (3, 3, 0.5), (6, 2, 0.9)])
def test_every_substring_is_found(n, k, threshold):
    """Sound, whatever the query's length, and even if it cuts a character in two."""
    module = plain(n, k) if threshold is None else with_list(n, k, threshold)
    shared = () if threshold is None else (module.train(TEXTS),)
    summary = module.build(TEXT, *shared)
    rnd = random.Random(1)
    for _ in range(2_000):
        start = rnd.randrange(len(TEXT) - 40)
        assert module.may_contain(summary, TEXT[start:start + rnd.randint(1, 32)], *shared)


def test_query_with_nothing_to_check_is_never_pruned():
    assert plain().may_contain(bytes(6_250), b"abc")
    assert not plain().may_contain(bytes(6_250), b"abcd")
    module = with_list()
    codes = sorted(int.from_bytes(gram, "little") for gram in (b"abcd", b"bcde"))
    shared = np.array(codes, dtype="<u8").tobytes()
    summary = bytes(6_250 - 1)
    assert module.may_contain(summary, b"abcde", shared)
    assert module.may_contain(summary, b"abc", shared)
    assert not module.may_contain(summary, b"abcdz", shared)


@pytest.mark.parametrize("arm,partitions", [("military_history", 6_926), ("wikipedia", 6_926), ("code", 9_423), ("python", 9_423)])
def test_summary_pays_the_arms_charge(arm, partitions):
    module = with_list(arm=arm)
    shared = np.arange(partitions // 8 + 1, dtype="<u8").tobytes()  # just over one byte's worth
    assert len(module.build(TEXT, b"")) == 6_250
    assert len(module.build(TEXT, shared)) == 6_250 - 2


def result(n=4, k=1, threshold=None, fitness=0.5, sound=True):
    return {"n": n, "k": k, "threshold": threshold, "fitness": fitness, "sound": sound}


def test_grid_has_the_agreed_settings():
    settings = grid_search.grid()
    assert len(settings) == 92 == len(set(settings))


def test_select_takes_the_highest_fitness_however_small_the_gain():
    none, listed = result(fitness=0.4529), result(threshold=0.95, fitness=0.4569)
    assert grid_search.select([none, listed]) == listed
    assert grid_search.select([listed, none]) == listed


def test_select_gives_an_exact_tie_to_the_earlier_setting():
    none, listed = result(fitness=0.45), result(threshold=0.95, fitness=0.45)
    assert grid_search.select([none, listed]) == none


def test_select_skips_unsound_settings():
    assert grid_search.select([result(fitness=0.9, sound=False), result(fitness=0.4)])["fitness"] == 0.4
    with pytest.raises(ValueError):
        grid_search.select([result(sound=False)])


def fake_score(calls):
    def score(path, arm):
        module = load(path.read_text())
        calls.append((module.N, module.K, getattr(module, "THRESHOLD", None)))
        return {"fitness": 0.4 + module.N / 100 - module.K / 1000, "sound": True}
    return score


def test_search_writes_each_program_resumes_and_rechecks_the_winner(tmp_path):
    calls = []
    winner = grid_search.search_arm("python", fake_score(calls), tmp_path)
    assert len(calls) == 93  # the grid, then the winner again
    assert set(calls) == set(grid_search.grid())
    assert (winner["n"], winner["k"], winner["threshold"]) == (6, 1, None)

    calls.clear()
    assert grid_search.search_arm("python", fake_score(calls), tmp_path) == winner
    assert calls == [(6, 1, None)]
    assert len((tmp_path / "python.jsonl").read_text().splitlines()) == 92


def test_search_stops_when_the_winner_does_not_score_the_same(tmp_path):
    scores = iter(range(1000))
    def unstable(path, arm):
        return {"fitness": next(scores) / 1000, "sound": True}
    with pytest.raises(ValueError, match="scored"):
        grid_search.search_arm("python", unstable, tmp_path)


def test_tuned_file_keeps_the_other_arms(tmp_path):
    path = tmp_path / "tuned.json"
    grid_search.write_tuned("code", {"n": 4}, path)
    grid_search.write_tuned("python", {"n": 5}, path)
    assert json.loads(path.read_text()) == {"code": {"n": 4}, "python": {"n": 5}}


def ribbon(threshold=0.9, arm="wikipedia"):
    from baselines import ribbon_search
    return load(ribbon_search.program_source(arm, threshold))


def random_text(seed: int, size: int = 30_000) -> bytes:
    return random.Random(seed).randbytes(size)


@pytest.mark.parametrize("size", [0, 3, 2_000, 30_000, 60_000])
def test_ribbon_filter_finds_every_substring(size):
    """Sound for an empty partition, a small one and one with more n-grams than the filter has bits."""
    module = ribbon()
    shared = module.train([TEXT] * 20)
    text = TEXT + random_text(1, size)
    summary = module.build(text, shared)
    rnd = random.Random(2)
    for _ in range(2_000):
        start = rnd.randrange(len(text) - 40)
        assert module.may_contain(summary, text[start:start + rnd.randint(1, 32)], shared)


def test_ribbon_filter_prunes_absent_n_grams():
    """An absent n-gram passes the first part half the time and both parts a quarter of the time."""
    module = ribbon()
    summary = module.build(random_text(1), b"")
    absent = random_text(3, 4 * 4_000)
    passed = sum(module.may_contain(summary, absent[i:i + 4], b"") for i in range(0, len(absent), 4))
    assert 0.25 * 4_000 * 0.9 < passed < 0.5 * 4_000


@pytest.mark.parametrize("arm,partitions", [("military_history", 6_926), ("wikipedia", 6_926), ("code", 9_423), ("python", 9_423)])
def test_ribbon_summary_pays_the_arms_charge(arm, partitions):
    module = ribbon(arm=arm)
    shared = np.arange(partitions // 8 + 1, dtype="<u8").tobytes()
    assert len(module.build(TEXT, b"")) == 6_250
    assert len(module.build(TEXT, shared)) == 6_250 - 2
    assert len(module.build(b"", shared)) == 6_250 - 2
