# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.98
M = 18000
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)).astype(np.uint32)
               for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop].astype(np.uint64))
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M]
    freq = np.sort(rg[order].astype(np.uint64))
    freq = np.concatenate([freq, np.full(M - len(freq), 0xFFFFFFFF, dtype=np.uint64)])
    head = np.array([len(stop)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()


def _parse(shared):
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    freq = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, freq


def _layout(shared, m):
    fb = (m + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb - 1) * 8
    return fb, size


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = _parse(shared)
    m = len(freq)
    fb, size = _layout(shared, m)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if m and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), m - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
    buf = np.frombuffer(text, dtype=np.uint8)
    w = max(len(buf) - N, 0)
    c4 = codes_of(text)[:w]
    c5 = c4 | (buf[N:N + w].astype(np.uint64) << np.uint64(32))
    keep = np.ones(w, dtype=bool)
    if len(stop) and w:
        at = np.minimum(np.searchsorted(stop, c4), len(stop) - 1)
        keep &= stop[at] != c4
    if m and w:
        at = np.minimum(np.searchsorted(freq, c4), m - 1)
        keep &= freq[at] != c4
    codes = np.unique(c5[keep])
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(min(3, max(1, round(0.693 * size / n))))
    for c in ALLC[:k]:
        p = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def _tables(shared):
    t = _CACHE.get(shared)
    if t is None:
        s, f = _parse(shared)
        fb, size = _layout(shared, len(f))
        lut = {c: -1 for c in s.tolist()}
        for i, c in enumerate(f.tolist()):
            if c not in lut:
                lut[c] = i
        t = (lut, fb, size)
        _CACHE[shared] = t
    return t


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    lut, fb, size = _tables(shared)
    consts = ALLC[:summary[0]]
    base = 1 + fb
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        j = lut.get(code)
        if j is not None:
            if j < 0:
                continue
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        if i + N >= len(query):
            continue
        code5 = code | (query[i + N] << 32)
        for c in consts:
            p = (((code5 * c) & MASK) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END