# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
CONST = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M = 16384
FREQ = 0.05
ANCH = 8
B8 = 14000  # bits for anchored 8-grams
MASK64 = (1 << 64) - 1


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    keep = counts >= max(1, math.ceil(FREQ * len(sampled)))
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")[:M]
    return np.sort(grams[order]).astype("<u4").tobytes()


def _sizes(shared):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    nd = len(shared) // 4
    mb = (nd + 7) // 8
    b8 = B8 // 8
    return nd, mb, b8, (total - mb - b8) * 8


def build(text: bytes, shared: bytes) -> bytes:
    nd, mb, b8, size = _sizes(shared)
    codes = np.unique(codes_of(text))
    dic = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    dbits = np.zeros(mb * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    abits = np.zeros(b8 * 8, dtype=bool)
    c8 = np.unique(codes_of(text, 8))
    if len(c8):
        h = c8 * np.uint64(C2)
        sel = ((h >> np.uint64(40)) % np.uint64(ANCH)) == 0
        h = h[sel]
        if len(h):
            pos = (h >> np.uint64(20)) % np.uint64(b8 * 8)
            abits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(abits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        _CACHE[shared] = ({c: i for i, c in enumerate(np.frombuffer(shared, dtype="<u4").tolist())},
                          _sizes(shared))
    dic, (nd, mb, b8, size) = _CACHE[shared]
    off = mb + b8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * CONST) & MASK64) >> 32) % size
        if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
            return False
    nb = b8 * 8
    for i in range(len(query) - 7):
        code = int.from_bytes(query[i:i + 8], "little")
        h = (code * C2) & MASK64
        if (h >> 40) % ANCH:
            continue
        p = (h >> 20) % nb
        if not (summary[mb + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END