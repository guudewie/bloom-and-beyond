# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
LOW = 0.25
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _split(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int.from_bytes(shared[:8], "little")
    arr = np.frombuffer(shared, dtype="<u4", offset=8).astype(np.uint64)
    return arr[:ns], arr[ns:]


def _member(sorted_arr, codes):
    if not len(sorted_arr) or not len(codes):
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _size(shared, nbytes):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = grams[counts >= hi].astype("<u4")
    dense = grams[(counts >= lo) & (counts < hi)].astype("<u4")
    return len(stop).to_bytes(8, "little") + stop.tobytes() + dense.tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    codes = np.unique(codes_of(text))
    stop, dense = _split(shared)
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    nbytes = (len(dense) + 7) // 8
    fbits = np.zeros(nbytes * 8, dtype=bool)
    hit, at = _member(dense, codes)
    fbits[at[hit]] = True
    codes = codes[~hit]
    size = _size(shared, nbytes)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d = _split(shared)
        nbytes = (len(d) + 7) // 8
        c = (frozenset(s.tolist()), {v: j for j, v in enumerate(d.tolist())},
             nbytes, _size(shared, nbytes))
        _CACHE[shared] = c
    stop, didx, nbytes, size = c
    M = (1 << 64) - 1
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = didx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) & M) >> 32) % size
        if not (summary[nbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END