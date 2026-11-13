# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


D6_MAX = 6000
D6_LO = 0.12
D6_HI = 0.88
STEP6 = 50


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT_MIN = 0.32
STOP_MIN = 0.97
DICT_MAX = 28000


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            s6.append(np.unique(codes_of(text, 6)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    m = (c6 >= D6_LO * (len(range(0, i + 1, STEP6)))) & (c6 <= D6_HI * len(range(0, i + 1, STEP6)))
    g6, c6 = g6[m], c6[m]
    if len(g6) > D6_MAX:
        g6 = g6[np.argsort(-c6, kind="stable")[:D6_MAX]]
    g6 = np.sort(g6)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(STOP_MIN * n)]
    keep = (counts >= math.ceil(DICT_MIN * n)) & (counts < math.ceil(STOP_MIN * n))
    g, c = grams[keep], counts[keep]
    if len(g) > DICT_MAX:
        g = g[np.argsort(-c, kind="stable")[:DICT_MAX]]
    g = np.sort(g)
    return (len(g).to_bytes(4, "little") + len(g6).to_bytes(4, "little")
            + g.astype("<u4").tobytes() + g6.astype("<u8").tobytes()
            + np.sort(stop).astype("<u4").tobytes())


def _parse(shared):
    d = int.from_bytes(shared[:4], "little")
    d6 = int.from_bytes(shared[4:8], "little")
    dic = np.frombuffer(shared, dtype="<u4", count=d, offset=8)
    dic6 = np.frombuffer(shared, dtype="<u8", count=d6, offset=8 + 4 * d)
    stop = np.frombuffer(shared, dtype="<u4", offset=8 + 4 * d + 8 * d6)
    return dic, stop, dic6


def _sizes(shared, d, d6):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1
    dbytes = (d + 7) // 8
    d6bytes = (d6 + 7) // 8
    return dbytes, d6bytes, (total - dbytes - d6bytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    dic, stop, dic6 = _parse(shared)
    d = len(dic)
    dbytes, d6bytes, size = _sizes(shared, d, len(dic6))
    b6 = np.zeros(d6bytes * 8, dtype=bool)
    if len(dic6):
        c6 = np.unique(codes_of(text, 6))
        b6[:len(dic6)] = np.isin(dic6.astype(np.uint64), c6)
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
    k = int(round(size / max(len(codes), 1) * 0.693))
    k = max(1, min(2, k))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        dic, stop, dic6 = _parse(shared)
        _CACHE[shared] = ({c: i for i, c in enumerate(dic.tolist())},
                          frozenset(stop.tolist()),
                          _sizes(shared, len(dic), len(dic6)),
                          {c: i for i, c in enumerate(dic6.tolist())})
    dic, stop, (dbytes, d6bytes, size), dic6 = _CACHE[shared]
    k = summary[0]
    consts = CONSTANTS[:k]
    o6 = 1 + dbytes
    off = 1 + dbytes + d6bytes
    for i in range(len(query) - 5):
        idx = dic6.get(int.from_bytes(query[i:i + 6], "little"))
        if idx is not None and not (summary[o6 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = dic.get(code)
        if idx is not None:
            if not (summary[1 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END