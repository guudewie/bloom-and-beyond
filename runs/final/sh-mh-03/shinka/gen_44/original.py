# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEP8 = 30
THRESHOLD = 0.95
THR8 = 0.90
CONST = 0x9E3779B97F4A7C15
EXACT = 20000
EXACT8 = 10000


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s4, s8 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(text, 4)).astype(np.uint32))
        if i % STEP8 == 0:
            s8.append(np.unique(codes_of(text, 8)))
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    thr = math.ceil(THRESHOLD * len(s4))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:EXACT]
    exact = np.sort(g2[order])
    del grams, counts, s4
    n8 = len(s8)
    g8, c8 = np.unique(np.concatenate(s8), return_counts=True)
    del s8
    t8 = math.ceil(THR8 * max(1, n8))
    keep = (c8 < t8) & (c8 >= 3)
    g8, c8 = g8[keep], c8[keep]
    p = c8 / max(1, n8)
    score = np.abs(p - 0.4)
    order = np.argsort(score, kind="stable")[:EXACT8]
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


def _bits(arr, codes):
    nb = (len(arr) + 7) // 8
    bits = np.zeros(nb * 8, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(arr) and len(codes):
        at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
        hit = arr[at] == codes
        bits[at[hit]] = True
    return np.packbits(bits, bitorder="little").tobytes(), hit


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, ex8 = _parse(shared)
    eb = (len(exact) + 7) // 8
    e8 = (len(ex8) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb - e8) * 8
    codes = np.unique(codes_of(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    p4, hit = _bits(exact, codes)
    codes = codes[~hit]
    p8, _ = _bits(ex8, np.unique(codes_of(text, 8)))
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return p4 + p8 + np.packbits(bits, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        s, e, e8 = _parse(shared)
        _C[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(e.tolist())},
                      {c: i for i, c in enumerate(e8.tolist())},
                      (len(e) + 7) // 8, (len(e8) + 7) // 8)
    stop, emap, e8map, eb, e8b = _C[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - eb - e8b) * 8
    for i in range(len(query) - 7):
        j = e8map.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[eb + (j >> 3)] >> (j & 7)) & 1:
            return False
    base = eb + e8b
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = emap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        position = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END