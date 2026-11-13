# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP4 = 10
STEP6 = 20
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
M4 = 20000
M6 = 10000
MB4 = M4 // 8
MB6 = M6 // 8


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(grams, counts, pending):
    allg = np.concatenate([grams] + pending)
    allc = np.concatenate([counts] + [np.ones(len(p), dtype=np.int64) for p in pending])
    u, inv = np.unique(allg, return_inverse=True)
    c = np.bincount(inv.ravel(), weights=allc).astype(np.int64)
    return u, c


def train(partitions) -> bytes:
    s4 = []
    g6 = np.zeros(0, dtype=np.uint64)
    c6 = np.zeros(0, dtype=np.int64)
    pend = []
    n6 = 0
    for i, text in enumerate(partitions):
        if i % STEP4 == 0:
            s4.append(np.unique(codes_of(text, 4)))
        if i % STEP6 == 0:
            pend.append(np.unique(codes_of(text, 6)))
            n6 += 1
            if len(pend) >= 20:
                g6, c6 = _merge(g6, c6, pend)
                pend = []
                keep = c6 >= max(2, int(0.01 * n6))
                g6, c6 = g6[keep], c6[keep]
    if pend:
        g6, c6 = _merge(g6, c6, pend)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(s4))
    stop = grams[isstop]
    rg, rc = grams[~isstop], counts[~isstop]
    dic4 = np.sort(rg[np.argsort(-rc, kind="stable")[:M4]])
    ok = c6 < THRESHOLD * max(n6, 1)
    g6, c6 = g6[ok], c6[ok]
    dic6 = np.sort(g6[np.argsort(-c6, kind="stable")[:M6]])
    return (len(stop).to_bytes(4, "little") + len(dic4).to_bytes(4, "little")
            + len(dic6).to_bytes(4, "little")
            + stop.astype("<u4").tobytes() + dic4.astype("<u4").tobytes()
            + dic6.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6].tobytes())


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    n4 = int.from_bytes(shared[4:8], "little")
    n6 = int.from_bytes(shared[8:12], "little")
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    d4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64); o += 4 * n4
    raw = np.frombuffer(shared[o:o + 6 * n6], dtype=np.uint8).reshape(-1, 6)
    full = np.zeros((n6, 8), dtype=np.uint8)
    full[:, :6] = raw
    d6 = full.reshape(-1).view("<u8").astype(np.uint64)
    return stop, d4, d6


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - MB4 - MB6) * 8


def _lookup(dic, codes):
    if not len(dic) or not len(codes):
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
    return dic[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop, d4, d6 = split_shared(shared)
    codes = np.unique(codes_of(text, 4))
    hit, at = _lookup(stop, codes)
    codes = codes[~hit]
    b4 = np.zeros(M4, dtype=bool)
    hit, at = _lookup(d4, codes)
    b4[at[hit]] = True
    codes = codes[~hit]
    b6 = np.zeros(M6, dtype=bool)
    c6 = np.unique(codes_of(text, 6))
    hit, at = _lookup(d6, c6)
    b6[at[hit]] = True
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(b4, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d4, d6 = split_shared(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(d4.tolist())},
                          {c: i for i, c in enumerate(d6.tolist())},
                          _size(shared))
    stop, dic4, dic6, size = _CACHE[shared]
    for i in range(len(query) - 5):
        j = dic6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[MB4 + (j >> 3)] >> (j & 7)) & 1:
            return False
    base = MB4 + MB6
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic4.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END