# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
CONSTANTS = (0x9E3779B97F4A7C15,)
C8 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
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
    return dbytes, (total - dbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    dic, stop = _parse(shared)
    d = len(dic)
    dbytes, size = _sizes(shared, d)
    allc = codes_of(text)
    codes = np.unique(allc)
    dic = dic.astype(np.uint64)
    pairpos = np.zeros(0, dtype=np.int64)
    if d and len(allc) > 4:
        at = np.minimum(np.searchsorted(dic, allc), d - 1)
        ind = dic[at] == allc
        m = len(allc) - 4
        ok = ind[:m] & ind[4:4 + m]
        c8 = allc[:m][ok] | (allc[4:4 + m][ok] << np.uint64(32))
        c8 = np.unique(c8)
        h = c8 * np.uint64(C8)
        h = h[(h >> np.uint64(61)) == 0]
        pairpos = h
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
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    if len(pairpos):
        p = (pairpos >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        dic, stop = _parse(shared)
        _CACHE[shared] = ({c: i for i, c in enumerate(dic.tolist())},
                          frozenset(stop.tolist()), _sizes(shared, len(dic)))
    dic, stop, (dbytes, size) = _CACHE[shared]
    off = dbytes
    L = len(query)
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            if i + 8 <= L:
                code2 = int.from_bytes(query[i + 4:i + 8], "little")
                if code2 in dic:
                    h = ((code | (code2 << 32)) * C8) & M64
                    if (h >> 61) == 0:
                        position = (h >> 32) % size
                        if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                            return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END