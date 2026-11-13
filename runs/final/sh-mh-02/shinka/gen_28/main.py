# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
LOW = 0.06
DMAX = 30000
C1 = 0x9E3779B97F4A7C15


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
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = grams[counts >= hi]
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    head = np.array([len(stop)], dtype="<u8")
    return np.concatenate([head, stop.astype("<u8"), mg.astype("<u8")]).astype("<u8").tobytes()


def _layout(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    if len(arr) == 0:
        stop, dic = arr, arr
    else:
        ns = int(arr[0])
        stop, dic = arr[1:1 + ns], arr[1 + ns:]
    dbytes = (len(dic) + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - dbytes) * 8
    return stop, dic, dbytes, size


def _remove(codes, table):
    if len(table) == 0 or len(codes) == 0:
        return codes, np.zeros(0, dtype=np.int64), np.zeros(len(codes), dtype=bool)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return codes[~hit], at[hit], hit


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, dbytes, size = _layout(shared)
    codes = np.unique(codes_of(text))
    codes, _, _ = _remove(codes, stop)
    dbits = np.zeros(dbytes * 8, dtype=bool)
    codes, idx, _ = _remove(codes, dic)
    dbits[idx] = True
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, dbytes, size = _layout(shared)
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())}, dbytes, size)
        _CACHE[shared] = c
    stop, dic, dbytes, size = c
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
