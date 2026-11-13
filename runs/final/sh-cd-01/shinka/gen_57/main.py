# EVOLVE-BLOCK-START
import math
import bisect

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
DICT_SIZE = 24000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT6 = 6000
M64 = (1 << 64) - 1


def h6_of(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return (c * np.uint64(CONST)) >> np.uint64(32)


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    n = n6 = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
            n += 1
        if i % 20 == 0:
            s6.append(np.unique(h6_of(text)).astype(np.uint32))
            n6 += 1
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    p = c6 / max(n6, 1)
    ok = (p >= 0.05) & (p <= 0.95)
    g6, p = g6[ok], p[ok]
    d6 = np.sort(g6[np.argsort(-(p * (1 - p)), kind="stable")[:DICT6]])
    d6b = np.array([len(d6)], dtype="<u4").tobytes() + d6.astype("<u4").tobytes()
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    thr = math.ceil(THRESHOLD * n)
    stop = grams[counts >= thr]
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:DICT_SIZE]
    dic = np.sort(g2[order])
    head = np.array([len(stop)], dtype="<u4").tobytes()
    return d6b + head + np.sort(stop).astype("<u4").tobytes() + dic.astype("<u4").tobytes()


def _d6(shared):
    n6 = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    return np.frombuffer(shared[4:4 + 4 * n6], dtype="<u4").astype(np.uint64), shared[4 + 4 * n6:]


def _parse(shared):
    shared = _d6(shared)[1]
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, dic


def _total(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    d6 = _d6(shared)[0]
    e6 = (len(d6) + 7) // 8
    total = _total(shared) - e6
    h6 = np.unique(h6_of(text))
    is6, at6 = _member(d6, h6)
    ex6 = np.zeros(e6 * 8, dtype=bool)
    ex6[at6[is6]] = True
    pre = np.packbits(ex6, bitorder="little").tobytes()
    bm_bytes = (len(dic) + 7) // 8
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isdic, at = _member(dic, codes)
    hits = np.unique(at[isdic])
    if 2 + 2 * len(hits) < bm_bytes:
        head = bytes([1]) + np.array([len(hits)], dtype="<u2").tobytes() \
            + hits.astype("<u2").tobytes()
    else:
        exact = np.zeros(bm_bytes * 8, dtype=bool)
        exact[hits] = True
        head = bytes([0]) + np.packbits(exact, bitorder="little").tobytes()
    bloom_bits = (total - len(head)) * 8
    rest = codes[~isdic]
    n = len(rest)
    best_k, best_f = 1, 2.0
    for kk in range(1, 5):
        f = (1 - math.exp(-kk * n / bloom_bits)) ** kk
        if f < best_f:
            best_f, best_k = f, kk
    head = bytes([head[0] | (best_k << 1)]) + head[1:]
    bits = np.zeros(bloom_bits, dtype=bool)
    h = rest * np.uint64(CONST)
    h1 = h >> np.uint64(32)
    h2 = (h & np.uint64(0xFFFFFFFF)) | np.uint64(1)
    for j in range(best_k):
        pos = (h1 + np.uint64(j) * h2) % np.uint64(bloom_bits)
        bits[pos.astype(np.int64)] = True
    return pre + head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        d6 = _d6(shared)[0]
        e6 = (len(d6) + 7) // 8
        c = (frozenset(stop.tolist()),
             {int(g): i for i, g in enumerate(dic.tolist())},
             (len(dic) + 7) // 8, _total(shared) - e6,
             {int(g): i for i, g in enumerate(d6.tolist())}, e6)
        _CACHE[shared] = c
    stop, dmap, bm_bytes, total, d6map, e6 = c
    if len(query) < N:
        return True
    for i in range(len(query) - 5):
        code = int.from_bytes(query[i:i + 6], "little")
        idx = d6map.get(((code * CONST) & M64) >> 32)
        if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
            return False
    summary = summary[e6:]
    mode = summary[0] & 1
    nk = summary[0] >> 1
    if mode == 1:
        k = summary[1] | (summary[2] << 8)
        hlen = 3 + 2 * k
        lst = None
    else:
        hlen = 1 + bm_bytes
    bloom_bits = (total - hlen) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if mode == 1:
                if lst is None:
                    lst = np.frombuffer(summary, dtype="<u2", count=k, offset=3).tolist()
                j = bisect.bisect_left(lst, idx)
                if j >= k or lst[j] != idx:
                    return False
            else:
                if not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
                    return False
            continue
        h = (code * CONST) & M64
        h1 = h >> 32
        h2 = (h & 0xFFFFFFFF) | 1
        for j in range(nk):
            p = ((h1 + j * h2) & M64) % bloom_bits
            if not (summary[hlen + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END