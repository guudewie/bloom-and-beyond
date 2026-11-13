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


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stopm = counts >= math.ceil(STOPF * len(sampled))
    stopg = np.sort(grams[stopm])
    keep = (counts >= math.ceil(FREQ * len(sampled))) & ~stopm
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")[:M]
    d = np.sort(grams[order])
    return (np.array([len(d)], dtype="<u4").tobytes() + d.astype("<u4").tobytes()
            + stopg.astype("<u4").tobytes())


def _parse(shared):
    nd = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    d = np.frombuffer(shared[4:4 + 4 * nd], dtype="<u4").astype(np.uint64)
    s = np.frombuffer(shared[4 + 4 * nd:], dtype="<u4").astype(np.uint64)
    return d, s


def _sizes(shared):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1
    nd = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    mb = (nd + 7) // 8
    return nd, mb, (total - mb) * 8


def build(text: bytes, shared: bytes) -> bytes:
    nd, mb, size = _sizes(shared)
    raw = codes_of(text)
    codes = np.unique(raw)
    stop, sl = _parse(shared)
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
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        d, s = _parse(shared)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(d.tolist())}, frozenset(s.tolist()),
                              _sizes(shared))
    stop, sl, (nd, mb, size) = _STOP_SETS[shared]
    k = summary[0]
    base = 1 + mb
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