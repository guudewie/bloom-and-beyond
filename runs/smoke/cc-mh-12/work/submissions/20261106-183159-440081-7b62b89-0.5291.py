import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.99
EXACT = 24576
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    s = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = grams[s]
    g, c = grams[~s], counts[~s]
    ex = np.sort(g[np.argsort(-c, kind="stable")[:EXACT]])
    return np.uint64(len(stop)).tobytes() + stop.astype("<u8").tobytes() + ex.astype("<u8").tobytes()


def _parse(shared):
    k = int(np.frombuffer(shared, dtype="<u8", count=1)[0])
    stop = np.frombuffer(shared, dtype="<u8", count=k, offset=8)
    ex = np.frombuffer(shared, dtype="<u8", offset=8 + 8 * k)
    return stop, ex


def _bsize(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - EXACT // 8) * 8


def _find(arr, codes):
    if not len(arr):
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    size = _bsize(shared)
    stop, ex = _parse(shared)
    codes = np.unique(codes_of(text))
    isstop, _ = _find(stop, codes)
    isex, at = _find(ex, codes)
    exbits = np.zeros(EXACT, dtype=bool)
    exbits[at[isex]] = True
    rest = codes[~isstop & ~isex]
    bits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return np.packbits(exbits, bitorder="little").tobytes() + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, ex = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()), {g: i for i, g in enumerate(ex.tolist())})
    stop, ex = _CACHE[shared]
    size = _bsize(shared)
    base = EXACT // 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = ex.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
