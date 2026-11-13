# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEPL = 20
THRESHOLD = 0.9
LOW = 0.07
D4 = 12000
D6 = 8000
D8 = 8000
HI6 = 0.80
HI8 = 0.85
C = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def raw(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def hn(data, n):
    return np.unique((raw(data, n) * np.uint64(C)) >> np.uint64(32))


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.bincount(inv, weights=allc).astype(np.int64)
    return ug, uc


def _pick(g, c, n, hi, lo, cap):
    if not n or not len(g):
        return np.zeros(0, dtype=np.uint64)
    ok = (c <= hi * n) & (c >= lo)
    g, c = g[ok], c[ok]
    if len(g) > cap:
        g = g[np.argsort(-c, kind="stable")[:cap]]
    return np.sort(g)


def train(partitions) -> bytes:
    s4 = []
    e = np.zeros(0, dtype=np.uint64)
    ei = np.zeros(0, dtype=np.int64)
    g6, c6, g8, c8 = e, ei, e, ei
    b6, b8 = [], []
    nl = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(raw(t, 4)))
        if i % STEPL == 0:
            b6.append(hn(t, 6))
            b8.append(hn(t, 8))
            nl += 1
            if len(b6) >= 25:
                g6, c6 = _merge(g6, c6, b6)
                g8, c8 = _merge(g8, c8, b8)
                b6, b8 = [], []
                k = c6 >= 2
                g6, c6 = g6[k], c6[k]
                k = c8 >= 2
                g8, c8 = g8[k], c8[k]
    if b6:
        g6, c6 = _merge(g6, c6, b6)
        g8, c8 = _merge(g8, c8, b8)
    d6 = _pick(g6, c6, nl, HI6, 2, D6)
    d8 = _pick(g8, c8, nl, HI8, 3, D8)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    ns = len(s4)
    hi = math.ceil(THRESHOLD * ns)
    lo = math.ceil(LOW * ns)
    stop = np.sort(grams[counts >= hi])
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > D4:
        mg = mg[np.argsort(-mc, kind="stable")[:D4]]
    mg = np.sort(mg)
    head = np.array([len(stop), len(mg), len(d6), len(d8)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()
            + d6.astype("<u4").tobytes() + d8.astype("<u4").tobytes())


def _parse(shared):
    e = np.zeros(0, dtype=np.uint64)
    if len(shared) < 16:
        stop = dic = d6 = d8 = e
    else:
        a, b, c, d = np.frombuffer(shared[:16], dtype="<u4").tolist()
        arr = np.frombuffer(shared[16:], dtype="<u4").astype(np.uint64)
        stop = arr[:a]
        dic = arr[a:a + b]
        d6 = arr[a + b:a + b + c]
        d8 = arr[a + b + c:a + b + c + d]
    b4 = (len(dic) + 7) // 8
    b6 = (len(d6) + 7) // 8
    b8 = (len(d8) + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - b4 - b6 - b8) * 8
    return stop, dic, d6, d8, b4, b6, b8, size


def _hits(codes, table):
    if len(table) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(0, dtype=np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return hit, at[hit]


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d6, d8, b4, b6, b8, size = _parse(shared)
    codes = np.unique(raw(text, 4))
    hit, _ = _hits(codes, stop)
    codes = codes[~hit]
    bits4 = np.zeros(b4 * 8, dtype=bool)
    hit, idx = _hits(codes, dic)
    bits4[idx] = True
    codes = codes[~hit]
    bits6 = np.zeros(b6 * 8, dtype=bool)
    _, idx = _hits(hn(text, 6), d6)
    bits6[idx] = True
    bits8 = np.zeros(b8 * 8, dtype=bool)
    _, idx = _hits(hn(text, 8), d8)
    bits8[idx] = True
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return b"".join(np.packbits(x, bitorder="little").tobytes()
                    for x in (bits4, bits6, bits8, bits))


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, d6, d8, b4, b6, b8, size = _parse(shared)
        m = {g: i for i, g in enumerate(dic.tolist())}
        for g in stop.tolist():
            m[g] = -1
        c = (m, {g: i for i, g in enumerate(d6.tolist())},
             {g: i for i, g in enumerate(d8.tolist())}, b4, b6, b8, size)
        _CACHE[shared] = c
    m, m6, m8, b4, b6, b8, size = c
    L = len(query)
    if m8:
        o = b4 + b6
        for i in range(L - 7):
            code = int.from_bytes(query[i:i + 8], "little")
            j = m8.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[o + (j >> 3)] >> (j & 7)) & 1:
                return False
    if m6:
        for i in range(L - 5):
            code = int.from_bytes(query[i:i + 6], "little")
            j = m6.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[b4 + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = b4 + b6 + b8
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        j = m.get(code)
        if j is not None:
            if j >= 0 and not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C) & M64) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END