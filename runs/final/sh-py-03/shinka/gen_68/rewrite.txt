# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
N = 4
M4 = 20000
M6 = 9000
H6 = 0x9E3779B97F4A7C15
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)


def codes_of(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def h6_of(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(H6)) >> np.uint64(32)).astype(np.uint32)


def train(partitions):
    s4, s6 = [], []
    for i, t in enumerate(partitions):
        if i % 10 == 0:
            s4.append(np.unique(codes_of(t)).astype(np.uint32))
        if i % 20 == 0:
            s6.append(np.unique(h6_of(t)))
    n4 = len(s4)
    g, c = np.unique(np.concatenate(s4), return_counts=True)
    del s4
    stop = np.sort(g[c >= math.ceil(0.99 * n4)]).astype("<u4")
    ok = c < math.ceil(0.99 * n4)
    g, c = g[ok], c[ok]
    g4 = np.sort(g[np.argsort(-c, kind="stable")[:M4]]).astype("<u4")
    n6 = len(s6)
    g, c = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    f = c / max(n6, 1)
    ok = (f >= 0.05) & (f <= 0.85)
    g, f = g[ok], f[ok]
    g6 = np.sort(g[np.argsort(np.abs(f - 0.4), kind="stable")[:M6]]).astype("<u4")
    head = np.array([len(stop), len(g4), len(g6)], dtype="<u4")
    return head.tobytes() + stop.tobytes() + g4.tobytes() + g6.tobytes()


def _parse(shared):
    a, b, d = np.frombuffer(shared[:12], dtype="<u4").tolist()
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * a], dtype="<u4").astype(np.uint64); o += 4 * a
    g4 = np.frombuffer(shared[o:o + 4 * b], dtype="<u4").astype(np.uint64); o += 4 * b
    g6 = np.frombuffer(shared[o:o + 4 * d], dtype="<u4")
    return stop, g4, g6


def _sizes(shared, nd):
    db = (nd + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    return db, (total - db - 1) * 8


def build(text, shared):
    stop, g4, g6 = _parse(shared)
    nd = len(g4) + len(g6)
    db, size = _sizes(shared, nd)
    dbits = np.zeros(db * 8, dtype=bool)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    if len(g4) and len(codes):
        at = np.minimum(np.searchsorted(g4, codes), len(g4) - 1)
        hit = g4[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    if len(g6):
        h = np.unique(h6_of(text))
        if len(h):
            at = np.minimum(np.searchsorted(g6, h), len(g6) - 1)
            hit = g6[at] == h
            dbits[len(g4) + at[hit]] = True
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(min(4, max(1, round(0.693 * size / n))))
    for c in ALLC[:k]:
        p = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_C = {}


def may_contain(summary, query, shared):
    if shared not in _C:
        stop, g4, g6 = _parse(shared)
        a = len(g4)
        db, size = _sizes(shared, a + len(g6))
        _C[shared] = (frozenset(stop.tolist()),
                      {c: i for i, c in enumerate(g4.tolist())},
                      {c: a + i for i, c in enumerate(g6.tolist())}, db, size)
    stop, d4, d6, db, size = _C[shared]
    consts = ALLC[:summary[0]]
    for i in range(len(query) - 5):
        c = int.from_bytes(query[i:i + 6], "little")
        idx = d6.get(((c * H6) % (1 << 64)) >> 32)
        if idx is not None and not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    base = 1 + db
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = d4.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for c in consts:
            p = (((code * c) % (1 << 64)) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END