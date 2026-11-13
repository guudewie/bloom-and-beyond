# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LOW = 0.08
D4 = 12000
D6 = 8000
D8 = 8000
HI8 = 0.85
STEP8 = 20
HI6 = 0.80
STEP6 = 20
C1 = 0x9E3779B97F4A7C15


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.bincount(inv, weights=allc).astype(np.int64)
    return ug, uc


def train(partitions) -> bytes:
    s4 = []
    g6 = np.zeros(0, dtype=np.uint64)
    c6 = np.zeros(0, dtype=np.int64)
    buf6 = []
    n6 = 0
    g8 = np.zeros(0, dtype=np.uint64)
    c8 = np.zeros(0, dtype=np.int64)
    buf8 = []
    n8 = 0
    for i, t in enumerate(partitions):
        if i % STEP8 == 0:
            buf8.append(np.unique(codes_n(t, 8)))
            n8 += 1
            if len(buf8) >= 25:
                g8, c8 = _merge(g8, c8, buf8)
                buf8 = []
                k = c8 >= 2
                g8, c8 = g8[k], c8[k]
        if i % STEP == 0:
            s4.append(np.unique(codes_n(t, 4)))
        if i % STEP6 == 0:
            buf6.append(np.unique(codes_n(t, 6)))
            n6 += 1
            if len(buf6) >= 30:
                g6, c6 = _merge(g6, c6, buf6)
                buf6 = []
                keep = c6 >= 2
                g6, c6 = g6[keep], c6[keep]
    if buf6:
        g6, c6 = _merge(g6, c6, buf6)
    if buf8:
        g8, c8 = _merge(g8, c8, buf8)
    if n8 and len(g8):
        ok = (c8 <= HI8 * n8) & (c8 >= 3)
        g, c = g8[ok], c8[ok]
        if len(g) > D8:
            g = g[np.argsort(-c, kind="stable")[:D8]]
        d8 = np.sort(g)
    else:
        d8 = np.zeros(0, dtype=np.uint64)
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
    if n6 > 0 and len(g6):
        ok = c6 <= HI6 * n6
        g, c = g6[ok], c6[ok]
        if len(g) > D6:
            g = g[np.argsort(-c, kind="stable")[:D6]]
        d6 = np.sort(g)
    else:
        d6 = np.zeros(0, dtype=np.uint64)
    head = np.array([len(stop), len(mg), len(d6), len(d8)], dtype="<u4").tobytes()
    return (head + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()
            + d6.astype("<u8").tobytes() + d8.astype("<u8").tobytes())


def _layout(shared):
    e = np.zeros(0, dtype=np.uint64)
    if len(shared) < 16:
        stop = dic = d6 = d8 = e
    else:
        a, b, c, d = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
        off = 16
        stop = np.frombuffer(shared[off:off + 4 * a], dtype="<u4").astype(np.uint64)
        off += 4 * a
        dic = np.frombuffer(shared[off:off + 4 * b], dtype="<u4").astype(np.uint64)
        off += 4 * b
        d6 = np.frombuffer(shared[off:off + 8 * c], dtype="<u8").astype(np.uint64)
        off += 8 * c
        d8 = np.frombuffer(shared[off:off + 8 * d], dtype="<u8").astype(np.uint64)
    b4 = (len(dic) + 7) // 8
    b6 = (len(d6) + 7) // 8
    b8 = (len(d8) + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - b4 - b6 - b8) * 8
    return stop, dic, d6, d8, b4, b6, b8, size


def _remove(codes, table):
    if len(table) == 0 or len(codes) == 0:
        return codes, np.zeros(0, dtype=np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return codes[~hit], at[hit]


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d6, d8, b4, b6, b8, size = _layout(shared)
    codes = np.unique(codes_n(text, 4))
    codes, _ = _remove(codes, stop)
    bits4 = np.zeros(b4 * 8, dtype=bool)
    codes, idx = _remove(codes, dic)
    bits4[idx] = True
    bits6 = np.zeros(b6 * 8, dtype=bool)
    _, idx6 = _remove(np.unique(codes_n(text, 6)), d6)
    bits6[idx6] = True
    bits8 = np.zeros(b8 * 8, dtype=bool)
    _, idx8 = _remove(np.unique(codes_n(text, 8)), d8)
    bits8[idx8] = True
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(bits4, bitorder="little").tobytes()
            + np.packbits(bits6, bitorder="little").tobytes()
            + np.packbits(bits8, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, d6, d8, b4, b6, b8, size = _layout(shared)
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())},
             {g: i for i, g in enumerate(d6.tolist())},
             {g: i for i, g in enumerate(d8.tolist())}, b4, b6, b8, size)
        _CACHE[shared] = c
    stop, dic, d6, d8, b4, b6, b8, size = c
    o8 = b4 + b6
    for i in range(len(query) - 7):
        j = d8.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - 5):
        j = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[b4 + (j >> 3)] >> (j & 7)) & 1:
            return False
    off = b4 + b6 + b8
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END