# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT = 22000
PAD = 0xFFFFFFFF
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)
C5 = (0xF1357AEA2E62A9C5, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9,
      0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x2545F4914F6CDD1D)
M64 = (1 << 64) - 1


def codes_n(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_n(t, N)) for i, t in enumerate(partitions) if i % STEP == 0]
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
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - DICT // 8 - 2) * 8


def _bestk(n, size):
    best, bk = 2.0, 1
    for kk in range(1, 7):
        fp = (1 - math.exp(-kk * n / size)) ** kk
        if fp < best:
            best, bk = fp, kk
    return bk, best


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    codes = np.unique(codes_n(text, N))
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
    n4 = max(len(codes), 1)
    k, fp4 = _bestk(n4, size)
    use5 = 0
    c5 = None
    if len(text) >= 5:
        c5 = np.unique(codes_n(text, 5))
        nt = n4 + len(c5)
        k2, fp2 = _bestk(nt, size)
        if nt / size < 0.12 and fp2 < 0.5 * fp4 + 1e-12:
            use5, k = 1, k2
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        p = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    if use5:
        for constant in C5[:k]:
            p = ((c5 * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
            bits[p.astype(np.int64)] = True
    return (bytes([k, use5]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    if shared not in _CACHE:
        dic, stop = _split(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {g: i for i, g in enumerate(dic.tolist()) if g != PAD})
    stop, dmap = _CACHE[shared]
    size = _size(shared)
    k = summary[0]
    use5 = summary[1]
    off = 2 + DICT // 8
    others = []
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        j = dmap.get(code)
        if j is not None:
            if not (summary[2 + (j >> 3)] >> (j & 7)) & 1:
                return False
        else:
            others.append(code)
    for code in others:
        for constant in CONSTANTS[:k]:
            p = (((code * constant) & M64) >> 32) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    if use5:
        for i in range(len(query) - 4):
            code = int.from_bytes(query[i:i + 5], "little")
            for constant in C5[:k]:
                p = (((code * constant) & M64) >> 32) % size
                if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                    return False
    return True
# EVOLVE-BLOCK-END