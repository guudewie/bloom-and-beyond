# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F)


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


M = 20000
FREQ = 0.2
STOPF = 0.99
M6 = 6000
MASK32 = np.uint64(0xFFFFFFFF)


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
            s6.append(np.unique(codes_of(text, 6)))
    ns = len(sampled)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    f6 = c6 / ns
    k6 = (f6 >= 0.05) & (f6 <= 0.8)
    g6, f6 = g6[k6], f6[k6]
    f4 = counts / ns

    def fq(c):
        at = np.minimum(np.searchsorted(grams, c), len(grams) - 1)
        return np.where(grams[at] == c, f4[at], 0.0)
    pa = fq(g6 & MASK32)
    pb = fq((g6 >> np.uint64(8)) & MASK32)
    pc = fq((g6 >> np.uint64(16)) & MASK32)
    gain = np.minimum(np.minimum(pa, pb), pc) - f6
    gain = gain * (1.0 - f6)
    o6 = np.argsort(-gain, kind="stable")[:M6]
    o6 = o6[gain[o6] > 0.05]
    g6 = np.sort(g6[o6])

    stopm = counts >= math.ceil(STOPF * ns)
    stopg = np.sort(grams[stopm])
    keep = (counts >= math.ceil(FREQ * ns)) & ~stopm
    gr, cn = grams[keep], counts[keep]
    order = np.argsort(-cn, kind="stable")[:M]
    d = np.sort(gr[order])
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
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1
    nd, n6 = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    mb = (nd + 7) // 8
    mb6 = (n6 + 7) // 8
    return nd, mb, mb6, (total - mb - mb6) * 8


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
    k = 2 if len(codes) < 0.45 * size else 1
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    st = _STOP_SETS.get(shared)
    if st is None:
        d, s, g6 = _parse(shared)
        st = ({c: i for i, c in enumerate(d.tolist())}, frozenset(s.tolist()),
              {c: i for i, c in enumerate(g6.tolist())}, _sizes(shared))
        _STOP_SETS[shared] = st
    stop, sl, d6, (nd, mb, mb6, size) = st
    k = summary[0]
    b6 = 1 + mb
    for i in range(len(query) - 5):
        idx = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if idx is not None and not (summary[b6 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    base = 1 + mb + mb6
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sl:
            continue
        idx = stop.get(code)
        if idx is not None:
            if not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS[:k]:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END