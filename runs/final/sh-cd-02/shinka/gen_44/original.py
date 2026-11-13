# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT = 22528
PAD = 0xFFFFFFFF
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)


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
    stop = np.sort(grams[isstop])
    rest, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:DICT]
    dic = np.sort(rest[order])
    if len(dic) < DICT:
        dic = np.concatenate([dic, np.full(DICT - len(dic), np.uint64(PAD), dtype=np.uint64)])
    return dic.astype("<u4").tobytes() + stop.astype("<u4").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    return arr[:DICT], arr[DICT:]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT // 8 - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    codes = np.unique(codes_of(text))
    dic, stop = _split(shared)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(DICT, dtype=bool)
    if len(codes):
        at = np.minimum(np.searchsorted(dic, codes), DICT - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    best, k = 2.0, 1
    for kk in range(1, len(CONSTANTS) + 1):
        fp = (1 - math.exp(-kk * n / size)) ** kk
        if fp < best:
            best, k = fp, kk
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    c = _CACHE.get(shared)
    if c is None:
        dic, stop = _split(shared)
        c = (frozenset(stop.tolist()),
             {g: i for i, g in enumerate(dic.tolist()) if g != PAD},
             _size(shared))
        _CACHE[shared] = c
    stop, dmap, size = c
    k = summary[0]
    off = 1 + DICT // 8
    others = []
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        j = dmap.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
        else:
            others.append(code)
    for code in others:
        for constant in CONSTANTS[:k]:
            p = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END