# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT_SIZE = 24000
CONST = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    n = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
            n += 1
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    thr = math.ceil(THRESHOLD * n)
    stop = grams[counts >= thr]
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:DICT_SIZE]
    dic = np.sort(g2[order])
    head = np.array([len(stop)], dtype="<u4").tobytes()
    return head + np.sort(stop).astype("<u4").tobytes() + dic.astype("<u4").tobytes()


def _parse(shared):
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, dic


def _sizes(shared, ndict):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    exact_bytes = (ndict + 7) // 8
    return exact_bytes, (total - 1 - exact_bytes) * 8


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    exact_bytes, bloom_bits = _sizes(shared, len(dic))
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
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}
_QC = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        exact_bytes, bloom_bits = _sizes(shared, len(dic))
        c = (frozenset(stop.tolist()),
             {int(g): i for i, g in enumerate(dic.tolist())},
             exact_bytes, bloom_bits)
        _CACHE[shared] = c
    stop, dmap, exact_bytes, bloom_bits = c
    q = _QC.get(query)
    if q is None:
        q = []
        for i in range(len(query) - N + 1):
            code = int.from_bytes(query[i:i + N], "little")
            if code in stop:
                continue
            idx = dmap.get(code)
            if idx is not None:
                q.append((idx, 0, 0))
            else:
                h = (code * CONST) & M64
                q.append((-1, h >> 32, (h & 0xFFFFFFFF) | 1))
        _QC[query] = q
    k = summary[0]
    base = 1 + exact_bytes
    for idx, h1, h2 in q:
        if idx >= 0:
            if not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        for j in range(k):
            p = ((h1 + j * h2) & M64) % bloom_bits
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
