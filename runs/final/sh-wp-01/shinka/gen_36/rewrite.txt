# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
C4 = 0x9E3779B97F4A7C15

D4_MIN = 0.38
STOP_MIN = 0.97
D4_MAX = 26000
D3_MIN = 0.25
D3_MAX = 8000


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _select(grams, counts, n, lo, hi, cap):
    keep = (counts >= math.ceil(lo * n)) & (counts < math.ceil(hi * n))
    g, c = grams[keep], counts[keep]
    if len(g) > cap:
        # prefer frequencies closest to 50%
        g = g[np.argsort(np.abs(c - n / 2), kind="stable")[:cap]]
    return np.sort(g)


def train(partitions) -> bytes:
    s4, s3 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(text, 4)))
            s3.append(np.unique(codes_of(text, 3)))
    n = len(s4)
    g4, c4 = np.unique(np.concatenate(s4), return_counts=True)
    g3, c3 = np.unique(np.concatenate(s3), return_counts=True)
    stop = np.sort(g4[c4 >= math.ceil(STOP_MIN * n)])
    d4 = _select(g4, c4, n, D4_MIN, STOP_MIN, D4_MAX)
    d3 = _select(g3, c3, n, D3_MIN, STOP_MIN, D3_MAX)
    return (len(d4).to_bytes(4, "little") + len(d3).to_bytes(4, "little")
            + d4.astype("<u4").tobytes() + d3.astype("<u4").tobytes()
            + stop.astype("<u4").tobytes())


def _parse(shared):
    a = int.from_bytes(shared[:4], "little")
    b = int.from_bytes(shared[4:8], "little")
    d4 = np.frombuffer(shared, dtype="<u4", count=a, offset=8)
    d3 = np.frombuffer(shared, dtype="<u4", count=b, offset=8 + 4 * a)
    stop = np.frombuffer(shared, dtype="<u4", offset=8 + 4 * (a + b))
    return d4, d3, stop


def _sizes(shared, a, b):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    b4 = (a + 7) // 8
    b3 = (b + 7) // 8
    return b4, b3, (total - b4 - b3) * 8


def _mark(dic, codes, nbytes):
    bits = np.zeros(nbytes * 8, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        bits[at[hit]] = True
    return bits, hit


def build(text: bytes, shared: bytes) -> bytes:
    d4, d3, stop = _parse(shared)
    b4, b3, size = _sizes(shared, len(d4), len(d3))
    codes = np.unique(codes_of(text, 4))
    stop = stop.astype(np.uint64)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    bits4, hit = _mark(d4.astype(np.uint64), codes, b4)
    codes = codes[~hit]
    c3 = np.unique(codes_of(text, 3))
    bits3, _ = _mark(d3.astype(np.uint64), c3, b3)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C4)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(bits4, bitorder="little").tobytes()
            + np.packbits(bits3, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        d4, d3, stop = _parse(shared)
        _CACHE[shared] = ({c: i for i, c in enumerate(d4.tolist())},
                          {c: i for i, c in enumerate(d3.tolist())},
                          frozenset(stop.tolist()), _sizes(shared, len(d4), len(d3)))
    d4, d3, stop, (b4, b3, size) = _CACHE[shared]
    for i in range(len(query) - 2):
        idx = d3.get(int.from_bytes(query[i:i + 3], "little"))
        if idx is not None:
            idx += b4 * 8
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    off = b4 + b3
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        idx = d4.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * C4) % (1 << 64)) >> 32) % size
        if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END