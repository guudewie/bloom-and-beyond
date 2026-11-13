# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
DICT_SIZE = 20000
CONST = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
NB = 6
W = 5
B_BYTES = 1700


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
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
    a_bytes = total - 2 - exact_bytes - B_BYTES
    return exact_bytes, a_bytes * 8, B_BYTES * 8


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def _best_k(n, m):
    best_k, best_f = 1, 2.0
    for k in range(1, 6):
        f = (1 - math.exp(-k * n / m)) ** k
        if f < best_f:
            best_f, best_k = f, k
    return best_k


def _bloom(hv, m):
    k = _best_k(len(hv), m)
    bits = np.zeros(m, dtype=bool)
    h1 = hv >> np.uint64(32)
    h2 = (hv & np.uint64(0xFFFFFFFF)) | np.uint64(1)
    for j in range(k):
        pos = (h1 + np.uint64(j) * h2) % np.uint64(m)
        bits[pos.astype(np.int64)] = True
    return k, np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic = _parse(shared)
    exact_bytes, a_bits, b_bits = _sizes(shared, len(dic))
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isdic, at = _member(dic, codes)
    exact = np.zeros(exact_bytes * 8, dtype=bool)
    exact[at[isdic]] = True
    rest = codes[~isdic]
    ka, bloom_a = _bloom(rest * np.uint64(CONST), a_bits)
    # winnowed 6-grams
    c6 = codes_of(text, NB)
    hb = c6 * np.uint64(C2)
    nw = len(hb) - W + 1
    if nw > 0:
        mn = hb[:nw].copy()
        for j in range(1, W):
            mn = np.minimum(mn, hb[j:j + nw])
        sel = np.unique(mn)
    else:
        sel = np.zeros(0, dtype=np.uint64)
    kb, bloom_b = _bloom(sel * np.uint64(CONST), b_bits)
    return (bytes([ka, kb]) + np.packbits(exact, bitorder="little").tobytes()
            + bloom_a + bloom_b)


_CACHE = {}


def _check(summary, base, m, k, hv):
    h1 = hv >> 32
    h2 = (hv & 0xFFFFFFFF) | 1
    for j in range(k):
        p = ((h1 + j * h2) & M64) % m
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        exact_bytes, a_bits, b_bits = _sizes(shared, len(dic))
        c = (frozenset(stop.tolist()),
             {int(g): i for i, g in enumerate(dic.tolist())},
             exact_bytes, a_bits, b_bits)
        _CACHE[shared] = c
    stop, dmap, exact_bytes, a_bits, b_bits = c
    ka = summary[0]
    kb = summary[1]
    base = 2 + exact_bytes
    base_b = base + a_bits // 8
    L = len(query)
    if L >= NB + W - 1:
        hs = [(int.from_bytes(query[i:i + NB], "little") * C2) & M64
              for i in range(L - NB + 1)]
        seen = set()
        for i in range(len(hs) - W + 1):
            mn = min(hs[i:i + W])
            if mn in seen:
                continue
            seen.add(mn)
            if not _check(summary, base_b, b_bits, kb, (mn * CONST) & M64):
                return False
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if not (summary[2 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        if not _check(summary, base, a_bits, ka, (code * CONST) & M64):
            return False
    return True
# EVOLVE-BLOCK-END
