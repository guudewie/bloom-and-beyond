# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def codes_of(data: bytes, n=N) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


M = 16384
FREQ = 0.15
STOPF = 0.99


M6 = 4000


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            s6.append(np.unique(codes_of(text, 6)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    n6s = len_s6 = None
    tot6 = max(1, (len(sampled) + 1) // 2)
    f6 = c6 / tot6
    k6 = (f6 >= 0.15) & (f6 <= 0.9)
    g6, f6 = g6[k6], f6[k6]
    o6 = np.argsort(np.abs(f6 - 0.5), kind="stable")[:M6]
    g6 = np.sort(g6[o6])
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stopm = counts >= math.ceil(STOPF * len(sampled))
    stopg = np.sort(grams[stopm])
    keep = (counts >= math.ceil(FREQ * len(sampled))) & ~stopm
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")[:M]
    d = np.sort(grams[order])
    return (np.array([len(d), len(g6)], dtype="<u4").tobytes() + d.astype("<u4").tobytes()
            + g6.astype("<u8").tobytes() + stopg.astype("<u4").tobytes())


def _parse(shared):
    nd, n6 = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    d = np.frombuffer(shared[8:8 + 4 * nd], dtype="<u4").astype(np.uint64)
    o = 8 + 4 * nd
    g6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64)
    s = np.frombuffer(shared[o + 8 * n6:], dtype="<u4").astype(np.uint64)
    return d, s, g6


def _sizes(shared):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    nd, n6 = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    mb = (nd + 7) // 8
    mb6 = (n6 + 7) // 8
    return nd, mb, mb6, (total - mb - mb6 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    nd, mb, mb6, size = _sizes(shared)
    codes = np.unique(codes_of(text))
    stop, sl, g6 = _parse(shared)
    b6 = np.zeros(mb6 * 8, dtype=bool)
    if len(g6):
        c6 = np.unique(codes_of(text, 6))
        if len(c6):
            at = np.minimum(np.searchsorted(g6, c6), len(g6) - 1)
            hit = g6[at] == c6
            b6[at[hit]] = True
    if len(sl) and len(codes):
        at = np.minimum(np.searchsorted(sl, codes), len(sl) - 1)
        codes = codes[sl[at] != codes]
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        hit = stop[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(round(size / n * math.log(2)))
    k = max(1, min(3, k))
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes() + bytes([k])
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        d, s, g6 = _parse(shared)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(d.tolist())}, frozenset(s.tolist()),
                              {c: i for i, c in enumerate(g6.tolist())})
    stop, sl, d6 = _STOP_SETS[shared]
    nd, mb, mb6, size = _sizes(shared)
    for i in range(len(query) - 5):
        idx = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if idx is not None and not (summary[mb + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    k = summary[mb + mb6]
    consts = CONSTANTS[:k]
    base = mb + mb6 + 1
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sl:
            continue
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END