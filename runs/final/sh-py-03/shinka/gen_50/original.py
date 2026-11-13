# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


DICT_MAX = 24000
DICT_MIN_DF = 0.15
MAX6 = 3000
STEP6 = 30


def codes6_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            s6.append(np.unique(codes6_of(text)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    n6 = len(s6)
    m6 = (c6 >= math.ceil(0.15 * n6)) & (c6 <= int(0.9 * n6))
    g6, c6 = g6[m6], c6[m6]
    g6 = np.sort(g6[np.argsort(-c6, kind="stable")[:MAX6]])
    del s6
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    mask = (counts < math.ceil(THRESHOLD * n)) & (counts >= DICT_MIN_DF * n)
    cg, cc = grams[mask], counts[mask]
    order = np.argsort(-cc, kind="stable")[:DICT_MAX]
    dic = np.sort(cg[order])
    header = np.array([len(stop), len(dic), len(g6)], dtype="<u4").tobytes()
    return (header + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()
            + g6.astype("<u8").tobytes())


def _parse(shared):
    if len(shared) < 12:
        z = np.zeros(0, np.uint64)
        return z, z, z
    ns, nd, n6 = np.frombuffer(shared[:12], dtype="<u4").tolist()
    stop = np.frombuffer(shared[12:12 + 4 * ns], dtype="<u4").astype(np.uint64)
    dic = np.frombuffer(shared[12 + 4 * ns:12 + 4 * ns + 4 * nd], dtype="<u4").astype(np.uint64)
    o = 12 + 4 * ns + 4 * nd
    d6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64)
    return stop, dic, d6


def _sizes(shared, nd, n6):
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    dict_bits = ((nd + 7) // 8) * 8
    b6 = ((n6 + 7) // 8) * 8
    return dict_bits, b6, total - dict_bits - b6


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d6 = _parse(shared)
    dict_bits, b6, size = _sizes(shared, len(dic), len(d6))
    bits6 = np.zeros(b6, dtype=bool)
    if len(d6):
        c6 = np.unique(codes6_of(text))
        if len(c6):
            at = np.minimum(np.searchsorted(d6, c6), len(d6) - 1)
            hit = d6[at] == c6
            bits6[at[hit]] = True
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dict_bits, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, dic, d6 = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(dic.tolist())}, len(dic),
                          {c: i for i, c in enumerate(d6.tolist())})
    stop, dic, nd, d6 = _CACHE[shared]
    dict_bits, b6, size = _sizes(shared, nd, len(d6))
    o6 = dict_bits
    if d6:
        for i in range(len(query) - 5):
            j = d6.get(int.from_bytes(query[i:i + 6], "little"))
            if j is not None:
                p = o6 + j
                if not (summary[p >> 3] >> (p & 7)) & 1:
                    return False
    off = (dict_bits + b6) >> 3
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END