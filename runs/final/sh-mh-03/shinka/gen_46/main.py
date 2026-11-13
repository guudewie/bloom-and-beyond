# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.95
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


EXACT = 20000
EXACT8 = 8000
STEP8 = 40
TARGET8 = 0.35


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled, s8 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % STEP8 == 0:
            s8.append(np.unique(codes_n(text, 8)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:EXACT]
    exact = np.sort(g2[order])
    del grams, counts, sampled
    g8, c8 = np.unique(np.concatenate(s8), return_counts=True)
    n8 = len(s8)
    del s8
    keep = c8 >= 2
    g8, c8 = g8[keep], c8[keep]
    dist = np.abs(c8 / float(n8) - TARGET8)
    order = np.argsort(dist, kind="stable")[:EXACT8]
    ex8 = np.sort(g8[order])
    head = np.array([len(stop), len(exact), len(ex8)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()
            + ex8.astype("<u8").tobytes())


def _parse(shared):
    head = np.frombuffer(shared[:12], dtype="<u4")
    ns, ne, n8 = int(head[0]), int(head[1]), int(head[2])
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    exact = np.frombuffer(shared[o:o + 4 * ne], dtype="<u4").astype(np.uint64); o += 4 * ne
    ex8 = np.frombuffer(shared[o:o + 8 * n8], dtype="<u8").astype(np.uint64)
    return stop, exact, ex8


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, ex8 = _parse(shared)
    ebytes = (len(exact) + 7) // 8
    e8b = (len(ex8) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes - e8b) * 8
    b8 = np.zeros(e8b * 8, dtype=bool)
    c8 = np.unique(codes_n(text, 8))
    if len(ex8) and len(c8):
        at = np.minimum(np.searchsorted(ex8, c8), len(ex8) - 1)
        h = ex8[at] == c8
        b8[at[h]] = True
    p8 = np.packbits(b8, bitorder="little").tobytes()
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    ebits = np.zeros(ebytes * 8, dtype=bool)
    if len(exact) and len(codes):
        at = np.minimum(np.searchsorted(exact, codes), len(exact) - 1)
        hit = exact[at] == codes
        ebits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(ebits, bitorder="little").tobytes() + p8
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, e, e8 = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(e.tolist())},
                              (len(e) + 7) // 8, {c: i for i, c in enumerate(e8.tolist())},
                              (len(e8) + 7) // 8)
    stop, emap, eb0, e8map, e8b = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb0 - e8b) * 8
    for i in range(len(query) - 7):
        j = e8map.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[eb0 + (j >> 3)] >> (j & 7)) & 1:
            return False
    ebytes = eb0 + e8b
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = emap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[ebytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END