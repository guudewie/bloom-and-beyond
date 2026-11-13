# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
C = 0x9E3779B97F4A7C15
C8 = 0xC2B2AE3D27D4EB4F
B8 = 1700
M64 = (1 << 64) - 1


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT_MIN = 0.38
STOP_MIN = 0.97
DICT_MAX = 26000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(STOP_MIN * n)]
    keep = (counts >= math.ceil(DICT_MIN * n)) & (counts < math.ceil(STOP_MIN * n))
    g, c = grams[keep], counts[keep]
    if len(g) > DICT_MAX:
        g = g[np.argsort(-c, kind="stable")[:DICT_MAX]]
    g = np.sort(g)
    return (len(g).to_bytes(4, "little") + g.astype("<u4").tobytes()
            + np.sort(stop).astype("<u4").tobytes())


def _parse(shared):
    d = int.from_bytes(shared[:4], "little")
    dic = np.frombuffer(shared, dtype="<u4", count=d, offset=4)
    stop = np.frombuffer(shared, dtype="<u4", offset=4 + 4 * d)
    return dic, stop


def _sizes(shared, d):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (d + 7) // 8
    return dbytes, (total - dbytes - B8) * 8


def build(text: bytes, shared: bytes) -> bytes:
    dic, stop = _parse(shared)
    d = len(dic)
    dbytes, size = _sizes(shared, d)
    codes = np.unique(codes_of(text))
    dic = dic.astype(np.uint64)
    stop = stop.astype(np.uint64)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if d and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), d - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    bits8 = np.zeros(B8 * 8, dtype=bool)
    c8 = codes_of(text, 8)
    if len(c8):
        h = c8 * np.uint64(C8)
        h = h[(h >> np.uint64(61)) == 0]
        if len(h):
            p = (h >> np.uint64(20)) % np.uint64(B8 * 8)
            bits8[p.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + np.packbits(bits8, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        dic, stop = _parse(shared)
        _CACHE[shared] = ({c: i for i, c in enumerate(dic.tolist())},
                          frozenset(stop.tolist()), _sizes(shared, len(dic)))
    dic, stop, (dbytes, size) = _CACHE[shared]
    off8 = dbytes + size // 8
    for i in range(len(query) - 7):
        h = (int.from_bytes(query[i:i + 8], "little") * C8) & M64
        if (h >> 61) == 0:
            p = (h >> 20) % (B8 * 8)
            if not (summary[off8 + (p >> 3)] >> (p & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * C) & M64) >> 32) % size
        if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END