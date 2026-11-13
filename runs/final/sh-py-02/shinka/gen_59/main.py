# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)
M = 16384
FREQ = 0.15
STOPF = 0.99
M6 = 10000


def codes_of(data: bytes, n=4) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s4, s6 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            s6.append(np.unique(codes_of(text, 6)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    f6 = c6 / max(1, len(s6))
    k6 = (f6 >= 0.10) & (f6 <= 0.9)
    g6, f6 = g6[k6], f6[k6]
    g6 = np.sort(g6[np.argsort(np.abs(f6 - 0.5), kind="stable")[:M6]])
    del s6
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    stopm = counts >= math.ceil(STOPF * len(s4))
    stopg = np.sort(grams[stopm])
    keep = (counts >= math.ceil(FREQ * len(s4))) & ~stopm
    grams, counts = grams[keep], counts[keep]
    d = np.sort(grams[np.argsort(-counts, kind="stable")[:M]])
    return (np.array([len(d), len(g6)], dtype="<u4").tobytes() + d.astype("<u4").tobytes()
            + g6.astype("<u8").tobytes() + stopg.astype("<u4").tobytes())


_CACHE = {}


def _layout(shared):
    r = _CACHE.get(shared)
    if r is not None:
        return r
    nd, n6 = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    d = np.frombuffer(shared[8:8 + 4 * nd], dtype="<u4").astype(np.uint64)
    o = 8 + 4 * nd
    g6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64)
    s = np.frombuffer(shared[o + 8 * n6:], dtype="<u4").astype(np.uint64)
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mb, mb6 = (nd + 7) // 8, (n6 + 7) // 8
    size = (total - mb - mb6 - 1) * 8
    r = (d, s, g6, mb, mb6, size,
         {c: i for i, c in enumerate(d.tolist())}, frozenset(s.tolist()),
         {c: i for i, c in enumerate(g6.tolist())})
    _CACHE[shared] = r
    return r


def _mark(dic, codes, nbits):
    bits = np.zeros(nbits, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        bits[at[hit]] = True
    return bits, hit


def build(text: bytes, shared: bytes) -> bytes:
    d, s, g6, mb, mb6, size = _layout(shared)[:6]
    b6, _ = _mark(g6, np.unique(codes_of(text, 6)), mb6 * 8)
    codes = np.unique(codes_of(text))
    _, st = _mark(s, codes, 0 if not len(s) else len(s))
    codes = codes[~st]
    dbits, hit = _mark(d, codes, mb * 8)
    codes = codes[~hit]
    k = max(1, min(4, int(round(size / max(len(codes), 1) * math.log(2)))))
    bits = np.zeros(size, dtype=bool)
    for c in CONSTANTS[:k]:
        p = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes() + bytes([k])
            + np.packbits(bits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    _, _, _, mb, mb6, size, dd, sl, d6 = _layout(shared)
    L = len(query)
    for i in range(L - 5):
        idx = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if idx is not None and not (summary[mb + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    consts = CONSTANTS[:summary[mb + mb6]]
    base = mb + mb6 + 1
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in sl:
            continue
        idx = dd.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for c in consts:
            p = (((code * c) & 0xFFFFFFFFFFFFFFFF) >> 32) % size
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END