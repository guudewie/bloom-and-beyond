# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]
M = 100000
import zlib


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
    dic = rg[order]
    return (len(stop).to_bytes(4, "little") + stop.astype("<u8").tobytes()
            + dic.astype("<u8").tobytes())


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    stop = np.frombuffer(shared[4:4 + 8 * ns], dtype="<u8")
    dic = np.frombuffer(shared[4 + 8 * ns:], dtype="<u8")
    return stop, dic


def _total(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def build(text: bytes, shared: bytes) -> bytes:
    total = _total(shared)
    codes = np.unique(codes_of(text))
    stop, dic = split_shared(shared)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nd = len(dic)
    ranks = np.full(len(codes), -1, dtype=np.int64)
    if nd and len(codes):
        order = np.argsort(dic, kind="stable")
        sd = dic[order]
        at = np.minimum(np.searchsorted(sd, codes), nd - 1)
        hit = sd[at] == codes
        ranks[hit] = order[at[hit]]
    m = nd
    while True:
        dbits = np.zeros(m, dtype=bool)
        sel = (ranks >= 0) & (ranks < m)
        dbits[ranks[sel]] = True
        comp = zlib.compress(np.packbits(dbits, bitorder="little").tobytes(), 9)
        if len(comp) + 6 <= total - 1500 or m == 0:
            break
        m = int(m * 0.85)
    if len(comp) + 6 > total - 8:
        m = 0
        comp = zlib.compress(b"", 9)
    rest = codes[~((ranks >= 0) & (ranks < m))]
    size = (total - 6 - len(comp)) * 8
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((rest * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (m.to_bytes(4, "little") + len(comp).to_bytes(2, "little") + comp
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}
_DEC = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d = split_shared(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(d.tolist())})
    stop, dic = _CACHE[shared]
    dec = _DEC.get(summary)
    if dec is None:
        m = int.from_bytes(summary[:4], "little")
        cl = int.from_bytes(summary[4:6], "little")
        head = zlib.decompress(summary[6:6 + cl])
        bloom = summary[6 + cl:]
        dec = (m, head, bloom, len(bloom) * 8)
        _DEC[summary] = dec
    m, head, bloom, size = dec
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None and j < m:
            if not (head[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        if size == 0:
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (bloom[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END