# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.98
CONST = 0x9E3779B97F4A7C15
CONST8 = 0xC2B2AE3D27D4EB4F
M = 30000
MB = M // 8
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = grams[isstop]
    rg, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:M]
    dic = np.sort(rg[order])
    return (len(stop).to_bytes(4, "little") + stop.astype("<u4").tobytes()
            + dic.astype("<u4").tobytes())


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    stop = np.frombuffer(shared[4:4 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[4 + 4 * ns:], dtype="<u4").astype(np.uint64)
    return stop, dic


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - MB) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    allc = codes_of(text)
    stop, dic = split_shared(shared)
    n = len(allc)
    isstop = np.zeros(n, dtype=bool)
    if len(stop) and n:
        at = np.minimum(np.searchsorted(stop, allc), len(stop) - 1)
        isstop = stop[at] == allc
    codes = np.unique(allc[~isstop])
    dbits = np.zeros(M, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(dbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    if n > 4:
        ok = (~isstop[:-4]) & (~isstop[4:])
        e = (allc[:-4] | (allc[4:] << np.uint64(32)))[ok]
        e = np.unique(e)
        if len(e):
            positions = ((e * np.uint64(CONST8)) >> np.uint64(32)) % np.uint64(size)
            bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d = split_shared(shared)
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(d.tolist())}, _size(shared))
        _CACHE[shared] = c
    stop, dic, size = c
    nq = len(query) - N + 1
    codes = []
    for i in range(nq):
        code = int.from_bytes(query[i:i + N], "little")
        codes.append(code)
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        position = (((code * CONST) & MASK) >> 32) % size
        if not (summary[MB + (position >> 3)] >> (position & 7)) & 1:
            return False
    for i in range(nq - 4):
        a, b = codes[i], codes[i + 4]
        if a in stop or b in stop:
            continue
        e = a | (b << 32)
        position = (((e * CONST8) & MASK) >> 32) % size
        if not (summary[MB + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END