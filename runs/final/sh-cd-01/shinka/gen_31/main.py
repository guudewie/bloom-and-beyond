# EVOLVE-BLOCK-START
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.99
DICT_SIZE = 48000
MIN_BLOOM = 1500
M64 = (1 << 64) - 1
CONST = 0x9E3779B97F4A7C15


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
    dic = g2[order]  # frequency order (descending)
    head = np.array([len(stop)], dtype="<u4").tobytes()
    return head + np.sort(stop).astype("<u4").tobytes() + dic.astype("<u4").tobytes()


_PARSED = {}


def _parse(shared):
    p = _PARSED.get(shared)
    if p is None:
        ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
        stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
        dic = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
        perm = np.argsort(dic, kind="stable")
        sdic = dic[perm]
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        p = (stop, dic, sdic, perm, total)
        _PARSED[shared] = p
    return p


def _member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, sdic, perm, total = _parse(shared)
    D = len(dic)
    codes = np.unique(codes_of(text))
    isstop, _ = _member(stop, codes)
    codes = codes[~isstop]
    isdic, at = _member(sdic, codes)
    dcodes = codes[isdic]
    ranks = perm[at[isdic]].astype(np.int64)
    other = codes[~isdic]
    bits = np.zeros(((D + 7) // 8) * 8, dtype=bool)
    bits[ranks] = True
    packed = np.packbits(bits, bitorder="little").tobytes()
    L = (D // 8) * 8
    header = 6
    while True:
        comp = zlib.compress(packed[:L // 8], 9) if L > 0 else b""
        if len(comp) <= total - header - MIN_BLOOM or L == 0:
            break
        L = (int(L * 0.9) // 8) * 8
    clen = len(comp)
    bloom_bytes = total - header - clen
    bloom_bits = bloom_bytes * 8
    rest = np.concatenate([other, dcodes[ranks >= L]])
    n = len(rest)
    best_k, best_f = 1, 2.0
    for k in range(1, 5):
        f = (1 - math.exp(-k * n / bloom_bits)) ** k
        if f < best_f:
            best_f, best_k = f, k
    bl = np.zeros(bloom_bits, dtype=bool)
    if n:
        h = rest * np.uint64(CONST)
        h1 = h >> np.uint64(32)
        h2 = (h & np.uint64(0xFFFFFFFF)) | np.uint64(1)
        for j in range(best_k):
            pos = (h1 + np.uint64(j) * h2) % np.uint64(bloom_bits)
            bl[pos.astype(np.int64)] = True
    head = bytes([best_k]) + L.to_bytes(3, "little") + clen.to_bytes(2, "little")
    return head + comp + np.packbits(bl, bitorder="little").tobytes()


_CACHE = {}
_SUMS = {}
_QCACHE = {}


def _ctx(shared):
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, sdic, perm, total = _parse(shared)
        c = (frozenset(stop.tolist()),
             {int(g): i for i, g in enumerate(dic.tolist())})
        _CACHE[shared] = c
    return c


def _decode(summary):
    s = _SUMS.get(summary)
    if s is None:
        k = summary[0]
        L = int.from_bytes(summary[1:4], "little")
        clen = int.from_bytes(summary[4:6], "little")
        bm = zlib.decompress(summary[6:6 + clen]) if clen else b""
        bloom = summary[6 + clen:]
        s = (k, L, bm, bloom, len(bloom) * 8)
        _SUMS[summary] = s
    return s


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    q = _QCACHE.get((query, shared))
    if q is None:
        stop, dmap = _ctx(shared)
        items = []
        for i in range(len(query) - N + 1):
            code = int.from_bytes(query[i:i + N], "little")
            if code in stop:
                continue
            r = dmap.get(code, -1)
            h = (code * CONST) & M64
            items.append((r, h >> 32, (h & 0xFFFFFFFF) | 1))
        q = items
        _QCACHE[(query, shared)] = q
    if not q:
        return True
    k, L, bm, bloom, bb = _decode(summary)
    for r, h1, h2 in q:
        if 0 <= r < L:
            if not (bm[r >> 3] >> (r & 7)) & 1:
                return False
            continue
        for j in range(k):
            p = ((h1 + j * h2) & M64) % bb
            if not (bloom[p >> 3] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
