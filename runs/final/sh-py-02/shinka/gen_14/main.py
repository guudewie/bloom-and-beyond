# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
THRESHOLD = 0.99
LOW = 0.2
MAXD = 20000
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def grams(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(grams(text, 4).astype(np.uint32)))
    n = len(sampled)
    if n == 0:
        return b""
    g, c = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(g[c >= hi]).astype("<u4")
    mid = (c >= math.ceil(LOW * n)) & (c < hi)
    mg, mc = g[mid], c[mid]
    d = np.sort(mg[np.argsort(-mc, kind="stable")[:MAXD]]).astype("<u4")
    return np.array([len(stop), len(d)], dtype="<u4").tobytes() + stop.tobytes() + d.tobytes()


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
    return dbytes, (total - dbytes) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, d = _parse(shared)
    dbytes, size = _sizes(shared, len(d))
    c4 = np.unique(grams(text, 4))
    ins, _ = _member(stop, c4)
    codes = c4[~ins]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    hit, at = _member(d, codes)
    dbits[at[hit]] = True
    tail = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    pos = ((tail * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    if len(stop) and len(text) >= 5:
        c5 = np.unique(grams(text, 5))
        pre = c5 & np.uint64(0xFFFFFFFF)
        m, _ = _member(stop, pre)
        e = c5[m]
        pos = ((e * np.uint64(C2)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d = _parse(shared)
        dbytes, size = _sizes(shared, len(d))
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(d.tolist())}, dbytes, size)
        _CACHE[shared] = c
    stop, dix, dbytes, size = c
    L = len(query)
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            if i + 5 <= L:
                c5 = int.from_bytes(query[i:i + 5], "little")
                p = (((c5 * C2) & M64) >> 32) % size
                if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
                    return False
            continue
        j = dix.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) & M64) >> 32) % size
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END