# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
C1 = 0x9E3779B97F4A7C15
SELC = 0xD6E8FEB86659FD93
LOW = 0.2
MAXD = 20000
LOAD = 0.69


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text).astype(np.uint32)))
    n = len(sampled)
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi]).astype("<u4")
    mid = (counts >= math.ceil(LOW * n)) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    order = np.argsort(-mc, kind="stable")[:MAXD]
    d = np.sort(mg[order]).astype("<u4")
    head = np.array([len(stop), len(d)], dtype="<u4").tobytes()
    return head + stop.tobytes() + d.tobytes()


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns, nd = np.frombuffer(shared[:8], dtype="<u4").tolist()
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint64)
    d = np.frombuffer(shared, dtype="<u4", count=nd, offset=8 + 4 * ns).astype(np.uint64)
    return stop, d


def _sizes(shared, nd):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (nd + 7) // 8
    return dbytes, (total - dbytes - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, d = _parse(shared)
    dbytes, size = _sizes(shared, len(d))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(d) and len(codes):
        at = np.minimum(np.searchsorted(d, codes), len(d) - 1)
        hit = d[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    t = int(min(256, math.ceil(256 * size * LOAD / n)))
    t = max(t, 1)
    if t < 256:
        sel = (codes * np.uint64(SELC)) >> np.uint64(56)
        codes = codes[sel < np.uint64(t)]
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return (bytes([t - 1]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}
M64 = (1 << 64) - 1


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d = _parse(shared)
        dbytes, size = _sizes(shared, len(d))
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(d.tolist())}, dbytes, size)
        _CACHE[shared] = c
    stop, dix, dbytes, size = c
    t = summary[0] + 1
    off = 1 + dbytes
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dix.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        if t < 256 and (((code * SELC) & M64) >> 56) >= t:
            continue
        p = (((code * C1) & M64) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END