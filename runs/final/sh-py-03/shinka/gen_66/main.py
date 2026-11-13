# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M = 20000
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


H6 = 0x9E3779B97F4A7C15
M6 = 5000


def h6_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(H6)) >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % 30 == 0:
            s6.append(np.unique(h6_of(text)))
    g, c = np.unique(np.concatenate(s6), return_counts=True)
    tot = len(s6)
    del s6
    ok = c <= 0.9 * tot
    g, c = g[ok], c[ok]
    o6 = np.argsort(-c, kind="stable")[:M6]
    g6 = np.sort(g[o6]).astype("<u4")
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop].astype(np.uint64))
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M]
    freq = np.sort(rg[order].astype(np.uint64))
    freq = np.concatenate([freq, np.full(M - len(freq), 0xFFFFFFFF, dtype=np.uint64)])
    head = np.array([len(stop), len(g6)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + freq.astype("<u4").tobytes()
            + g6.tobytes())


def _parse(shared):
    ns, n6 = np.frombuffer(shared[:8], dtype="<u4").tolist()
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    end = len(shared) - 4 * n6
    freq = np.frombuffer(shared[8 + 4 * ns:end], dtype="<u4").astype(np.uint64)
    g6 = np.frombuffer(shared[end:], dtype="<u4")
    return stop, freq, g6


def _size(shared, fb):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq, g6 = _parse(shared)
    m = len(freq)
    fb = (m + len(g6) + 7) // 8
    size = _size(shared, fb)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if len(g6):
        h = np.unique(h6_of(text))
        if len(h):
            at = np.minimum(np.searchsorted(g6, h), len(g6) - 1)
            hit = g6[at] == h
            fbits[m + at[hit]] = True
    if m and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), m - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(min(2, max(1, round(0.693 * size / n))))
    for c in ALLC[:k]:
        positions = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f, g6 = _parse(shared)
        fl = f.tolist()
        m = len(fl)
        fb = (m + len(g6) + 7) // 8
        _CACHE[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(fl)},
                          fb, _size(shared, fb),
                          {c: m + i for i, c in enumerate(g6.tolist())})
    stop, fidx, fb, size, d6 = _CACHE[shared]
    consts = ALLC[:summary[0]]
    base = 1 + fb
    if d6:
        for i in range(len(query) - 5):
            c6 = int.from_bytes(query[i:i + 6], "little")
            hv = ((c6 * H6) % (1 << 64)) >> 32
            j = d6.get(hv)
            if j is not None and not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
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