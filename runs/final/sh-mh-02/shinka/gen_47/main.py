# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
DMAX = 11000
LOW = 0.07
STEP6 = 20
D6 = 8000
HI6 = 0.80
D8 = 8000
M64 = (1 << 64) - 1


def hn_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return np.unique((codes * np.uint64(C)) >> np.uint64(32))


def h6_of(data: bytes) -> np.ndarray:
    return hn_of(data, 6)


def _mark(table, h):
    bits = np.zeros(((len(table) + 7) // 8) * 8, dtype=bool)
    if len(table) and len(h):
        at = np.minimum(np.searchsorted(table, h), len(table) - 1)
        bits[at[table[at] == h]] = True
    return np.packbits(bits, bitorder="little").tobytes()


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.bincount(inv, weights=allc).astype(np.int64)
    return ug, uc


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    g6 = np.zeros(0, dtype=np.uint64)
    c6 = np.zeros(0, dtype=np.int64)
    buf6 = []
    n6 = 0
    g8 = np.zeros(0, dtype=np.uint64)
    c8 = np.zeros(0, dtype=np.int64)
    buf8 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            buf6.append(h6_of(text))
            buf8.append(hn_of(text, 8))
            n6 += 1
            if len(buf8) >= 30:
                g8, c8 = _merge(g8, c8, buf8)
                buf8 = []
                keep = c8 >= 2
                g8, c8 = g8[keep], c8[keep]
            if len(buf6) >= 30:
                g6, c6 = _merge(g6, c6, buf6)
                buf6 = []
                keep = c6 >= 2
                g6, c6 = g6[keep], c6[keep]
    if buf6:
        g6, c6 = _merge(g6, c6, buf6)
    if buf8:
        g8, c8 = _merge(g8, c8, buf8)
    d8 = np.zeros(0, dtype=np.uint64)
    if n6 and len(g8):
        ok = (c8 <= HI6 * n6) & (c8 >= 2)
        g, cc = g8[ok], c8[ok]
        if len(g) > D8:
            g = g[np.argsort(-cc, kind="stable")[:D8]]
        d8 = np.sort(g)
    d6 = np.zeros(0, dtype=np.uint64)
    if n6 and len(g6):
        ok = c6 <= HI6 * n6
        g, cc = g6[ok], c6[ok]
        if len(g) > D6:
            g = g[np.argsort(-cc, kind="stable")[:D6]]
        d6 = np.sort(g)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = np.sort(grams[counts >= hi])
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    return (len(stop).to_bytes(4, "little") + len(mg).to_bytes(4, "little")
            + len(d6).to_bytes(4, "little")
            + stop.astype("<u4").tobytes()
            + mg.astype("<u4").tobytes() + d6.astype("<u4").tobytes()
            + d8.astype("<u4").tobytes())


def _parse(shared):
    if len(shared) < 12:
        e = np.zeros(0, dtype=np.uint64)
        return e, e, e, e
    ns = int.from_bytes(shared[:4], "little")
    nd = int.from_bytes(shared[4:8], "little")
    n6 = int.from_bytes(shared[8:12], "little")
    arr = np.frombuffer(shared[12:], dtype="<u4").astype(np.uint64)
    return (arr[:ns], arr[ns:ns + nd], arr[ns + nd:ns + nd + n6],
            arr[ns + nd + n6:])


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = np.unique(codes_of(text))
    stop, dic, d6, d8 = _parse(shared)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbytes = (len(dic) + 7) // 8
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        ind = dic[at] == codes
        dbits[at[ind]] = True
        codes = codes[~ind]
    head = np.packbits(dbits, bitorder="little").tobytes()
    b6 = (len(d6) + 7) // 8
    bits6 = np.zeros(b6 * 8, dtype=bool)
    if len(d6):
        h = h6_of(text)
        if len(h):
            at = np.minimum(np.searchsorted(d6, h), len(d6) - 1)
            bits6[at[d6[at] == h]] = True
    head += np.packbits(bits6, bitorder="little").tobytes()
    dbytes += b6
    head += _mark(d8, hn_of(text, 8))
    dbytes += (len(d8) + 7) // 8
    size = (total - dbytes) * 8
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d, d6, d8 = _parse(shared)
        m = {g: i for i, g in enumerate(d.tolist())}
        for g in s.tolist():
            m[g] = -1
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        b4 = (len(d) + 7) // 8
        m6 = {g: i for i, g in enumerate(d6.tolist())}
        m8 = {g: i for i, g in enumerate(d8.tolist())}
        o8 = b4 + (len(d6) + 7) // 8
        dbytes = o8 + (len(d8) + 7) // 8
        c = (m, dbytes, (total - dbytes) * 8, m6, b4, m8, o8)
        _CACHE[shared] = c
    m, dbytes, size, m6, b4, m8, o8 = c
    if m8:
        for i in range(len(query) - 7):
            code = int.from_bytes(query[i:i + 8], "little")
            j = m8.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
                return False
    if m6:
        for i in range(len(query) - 5):
            code = int.from_bytes(query[i:i + 6], "little")
            j = m6.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[b4 + (j >> 3)] >> (j & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        j = m.get(code)
        if j is not None:
            if j >= 0 and not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END