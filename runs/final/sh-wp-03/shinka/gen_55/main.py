# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.12
STOPT = 0.95
MAXF = 22000
C = 0x9E3779B97F4A7C15
M5 = 6000
STEP5 = 25


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes5_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - 4, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(5):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    s5 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP5 == 0:
            s5.append(np.unique(codes5_of(text)))
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    n5 = math.ceil(len(sampled) * STEP / STEP5)
    n5 = max(1, (len(sampled) * STEP + STEP5 - 1) // STEP5)
    ok = (c5 >= math.ceil(0.10 * n5)) & (c5 < math.ceil(0.85 * n5))
    g5, c5 = g5[ok], c5[ok]
    g5 = np.sort(g5[np.argsort(-c5, kind="stable")[:M5]])
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = counts >= math.ceil(STOPT * len(sampled))
    sl = np.sort(grams[hi])
    keep = (counts >= math.ceil(THRESHOLD * len(sampled))) & ~hi
    g, c = grams[keep], counts[keep]
    if len(g) > MAXF:
        g = g[np.argsort(-c, kind="stable")[:MAXF]]
    return (np.array([len(sl), len(g), len(g5)], dtype="<u4").tobytes()
            + sl.astype("<u4").tobytes() + np.sort(g).astype("<u4").tobytes()
            + g5.astype("<u8").tobytes())


def _split3(shared):
    if not shared:
        z = np.zeros(0, np.uint64)
        return z, z, z
    h = np.frombuffer(shared[:12], dtype="<u4")
    a, b, c = int(h[0]), int(h[1]), int(h[2])
    p = 12
    sl = np.frombuffer(shared[p:p + 4 * a], dtype="<u4").astype(np.uint64); p += 4 * a
    g = np.frombuffer(shared[p:p + 4 * b], dtype="<u4").astype(np.uint64); p += 4 * b
    g5 = np.frombuffer(shared[p:p + 8 * c], dtype="<u8").astype(np.uint64)
    return sl, g, g5


def build(text: bytes, shared: bytes) -> bytes:
    sl, stop, g5 = _split3(shared)
    m = len(stop)
    eb = (m + 7) // 8
    e5 = (len(g5) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb - e5) * 8
    ex5 = np.zeros(e5 * 8, dtype=bool)
    if len(g5):
        c5 = np.unique(codes5_of(text))
        if len(c5):
            at = np.minimum(np.searchsorted(g5, c5), len(g5) - 1)
            hit = g5[at] == c5
            ex5[at[hit]] = True
    codes = np.unique(codes_of(text))
    if len(sl) and len(codes):
        at = np.minimum(np.searchsorted(sl, codes), len(sl) - 1)
        codes = codes[sl[at] != codes]
    exact = np.zeros(eb * 8, dtype=bool)
    if m and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), m - 1)
        hit = stop[at] == codes
        exact[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + np.packbits(ex5, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        sl, ex, g5 = _split3(shared)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(ex.tolist())}, frozenset(sl.tolist()),
                              {c: i for i, c in enumerate(g5.tolist())})
    stop, sls, d5 = _STOP_SETS[shared]
    eb = (len(stop) + 7) // 8
    e5 = (len(d5) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb - e5) * 8
    if d5:
        off = eb + size // 8
        for i in range(len(query) - 4):
            idx = d5.get(int.from_bytes(query[i:i + 5], "little"))
            if idx is not None and not (summary[off + (idx >> 3)] >> (idx & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sls:
            continue
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[eb + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END