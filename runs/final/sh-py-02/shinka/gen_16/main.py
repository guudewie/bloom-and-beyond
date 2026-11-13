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
M8 = 16
MASK = (1 << 64) - 1


def grams(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions) -> bytes:
    sampled = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(grams(text, 4).astype(np.uint32)))
    n = len(sampled)
    if n == 0:
        return b""
    g, cnt = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(g[cnt >= hi]).astype("<u4")
    mid = (cnt >= math.ceil(LOW * n)) & (cnt < hi)
    mg, mc = g[mid], cnt[mid]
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
    db = (nd + 7) // 8
    return db, (total - db) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, d = _parse(shared)
    db, size = _sizes(shared, len(d))
    codes = np.unique(grams(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(db * 8, dtype=bool)
    if len(d) and len(codes):
        at = np.minimum(np.searchsorted(d, codes), len(d) - 1)
        hit = d[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        p = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    e = np.unique(grams(text, 8))
    if len(e):
        h = e * np.uint64(C2)
        sel = ((h >> np.uint64(40)) % np.uint64(M8)) == 0
        h = h[sel]
        if len(h):
            p = (h >> np.uint64(8)) % np.uint64(size)
            bits[p.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d = _parse(shared)
        db, size = _sizes(shared, len(d))
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(d.tolist())}, db, size)
        _CACHE[shared] = c
    stop, dix, db, size = c
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dix.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) & MASK) >> 32) % size
        if not (summary[db + (p >> 3)] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - 7):
        h = (int.from_bytes(query[i:i + 8], "little") * C2) & MASK
        if (h >> 40) % M8 == 0:
            p = (h >> 8) % size
            if not (summary[db + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END