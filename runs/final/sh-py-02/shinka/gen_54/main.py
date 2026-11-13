# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


M = 20000
FREQ = 0.2
STOPF = 0.99


M6 = 4000


def codes6(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions) -> bytes:
    sampled, s6 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            s6.append(np.unique(codes6(text)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    f6 = c6 / max(1, len(s6))
    del s6
    k6 = (f6 >= 0.15) & (f6 <= 0.9)
    g6, f6 = g6[k6], f6[k6]
    g6 = np.sort(g6[np.argsort(np.abs(f6 - 0.5), kind="stable")[:M6]])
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
    nd, n6 = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    mb6 = (n6 + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1 - mb6
    mb = (nd + 7) // 8
    return nd, mb, (total - mb) * 8, mb6


def build(text: bytes, shared: bytes) -> bytes:
    nd, mb, size, mb6 = _sizes(shared)
    raw = codes_of(text)
    codes = np.unique(raw)
    stop, sl, g6 = _parse(shared)
    b6 = np.zeros(mb6 * 8, dtype=bool)
    if len(g6):
        c6 = np.unique(codes6(text))
        if len(c6):
            at = np.minimum(np.searchsorted(g6, c6), len(g6) - 1)
            hit = g6[at] == c6
            b6[at[hit]] = True
    extra = np.zeros(0, dtype=np.uint64)
    if len(sl) and len(raw) > 1:
        a = np.minimum(np.searchsorted(sl, raw), len(sl) - 1)
        ins = sl[a] == raw
        both = ins[:-1] & ins[1:]
        c5 = raw[:-1][both] | ((raw[1:][both] >> np.uint64(24)) << np.uint64(32))
        extra = np.unique(c5) | np.uint64(1 << 48)
    if len(sl) and len(codes):
        at = np.minimum(np.searchsorted(sl, codes), len(sl) - 1)
        codes = codes[sl[at] != codes]
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        hit = stop[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    codes = np.concatenate([codes, extra])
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
    if shared not in _STOP_SETS:
        d, s, g6 = _parse(shared)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(d.tolist())}, frozenset(s.tolist()),
                              _sizes(shared), {c: i for i, c in enumerate(g6.tolist())})
    stop, sl, (nd, mb, size, mb6), d6 = _STOP_SETS[shared]
    o6 = 1 + mb
    for i in range(len(query) - 5):
        idx = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if idx is not None and not (summary[o6 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    k = summary[0]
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
    for i in range(len(query) - 4):
        c5 = int.from_bytes(query[i:i + 5], "little")
        if (c5 & 0xFFFFFFFF) in sl and (c5 >> 8) in sl:
            code = c5 | (1 << 48)
            for constant in CONSTANTS[:k]:
                position = (((code * constant) % (1 << 64)) >> 32) % size
                if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                    return False
    return True
# EVOLVE-BLOCK-END