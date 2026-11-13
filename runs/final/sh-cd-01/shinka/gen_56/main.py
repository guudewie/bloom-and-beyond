# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
DICT_SIZE = 17500
DICT6 = 6000
STEP6 = 20
M64 = (1 << 64) - 1
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes_n(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def h6_of(data):
    c = codes_n(data, 6)
    return ((c * np.uint64(CONST)) >> np.uint64(32)).astype(np.uint64)


def train(partitions) -> bytes:
    s4, s6 = [], []
    n4 = n6 = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(text)).astype(np.uint32))
            n4 += 1
        if i % STEP6 == 0:
            s6.append(np.unique(h6_of(text)).astype(np.uint32))
            n6 += 1
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    del s4
    thr = math.ceil(THRESHOLD * n4)
    stop = grams[counts >= thr]
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:DICT_SIZE]
    dic = np.sort(g2[order])
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    p = c6 / max(n6, 1)
    ok = (p >= 0.05) & (p <= 0.95)
    g6, p = g6[ok], p[ok]
    o6 = np.argsort(-(p * (1 - p)), kind="stable")[:DICT6]
    d6 = np.sort(g6[o6])
    head = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return (head + np.sort(stop).astype("<u4").tobytes()
            + dic.astype("<u4").tobytes() + d6.astype("<u4").tobytes())


def _parse(shared):
    ns, nd = np.frombuffer(shared[:8], dtype="<u4").tolist()
    o = 8
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    dic = np.frombuffer(shared[o:o + 4 * nd], dtype="<u4").astype(np.uint64)
    o += 4 * nd
    d6 = np.frombuffer(shared[o:], dtype="<u4").astype(np.uint64)
    return stop, dic, d6


def _sizes(shared, ndict, nd6):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    eb = (ndict + 7) // 8
    e6 = (nd6 + 7) // 8
    return eb, e6, (total - 1 - eb - e6) * 8


def _member(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d6 = _parse(shared)
    exact_bytes, e6, bloom_bits = _sizes(shared, len(dic), len(d6))
    h6 = np.unique(h6_of(text))
    is6, at6 = _member(d6, h6)
    ex6 = np.zeros(e6 * 8, dtype=bool)
    ex6[at6[is6]] = True
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isdic, at = _member(dic, codes)
    exact = np.zeros(exact_bytes * 8, dtype=bool)
    exact[at[isdic]] = True
    rest = codes[~isdic]
    n = len(rest)
    best_k, best_f = 1, 2.0
    for k in range(1, 5):
        f = (1 - math.exp(-k * n / bloom_bits)) ** k
        if f < best_f:
            best_f, best_k = f, k
    bits = np.zeros(bloom_bits, dtype=bool)
    h = rest * np.uint64(CONST)
    h1 = h >> np.uint64(32)
    h2 = (h & np.uint64(0xFFFFFFFF)) | np.uint64(1)
    for j in range(best_k):
        pos = (h1 + np.uint64(j) * h2) % np.uint64(bloom_bits)
        bits[pos.astype(np.int64)] = True
    return (bytes([best_k]) + np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(ex6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, d6 = _parse(shared)
        exact_bytes, e6, bloom_bits = _sizes(shared, len(dic), len(d6))
        c = (frozenset(stop.tolist()),
             {int(g): i for i, g in enumerate(dic.tolist())},
             {int(g): i for i, g in enumerate(d6.tolist())},
             exact_bytes, e6, bloom_bits)
        _CACHE[shared] = c
    stop, dmap, d6map, exact_bytes, e6, bloom_bits = c
    b6 = 1 + exact_bytes
    for i in range(len(query) - 5):
        code = int.from_bytes(query[i:i + 6], "little")
        hv = ((code * CONST) & M64) >> 32
        idx = d6map.get(hv)
        if idx is not None and not (summary[b6 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    k = summary[0]
    base = 1 + exact_bytes + e6
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        h = (code * CONST) & M64
        h1 = h >> 32
        h2 = (h & 0xFFFFFFFF) | 1
        for j in range(k):
            p = ((h1 + j * h2) & M64) % bloom_bits
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END