# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP4 = 10
STEPL = 15
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
M4 = 16000
M6 = 11000
M8 = 7000
MB4 = M4 // 8
MB6 = M6 // 8
MB8 = M8 // 8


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


class _Acc:
    def __init__(self):
        self.g = np.zeros(0, dtype=np.uint64)
        self.c = np.zeros(0, dtype=np.int64)
        self.p = []
        self.n = 0

    def add(self, codes):
        self.p.append(codes)
        self.n += 1
        if len(self.p) >= 20:
            self.g, self.c = _merge(self.g, self.c, self.p)
            self.p = []
            keep = self.c >= max(2, int(0.008 * self.n))
            self.g, self.c = self.g[keep], self.c[keep]

    def top(self, m):
        if self.p:
            self.g, self.c = _merge(self.g, self.c, self.p)
            self.p = []
        ok = self.c < THRESHOLD * max(self.n, 1)
        g, c = self.g[ok], self.c[ok]
        return np.sort(g[np.argsort(-c, kind="stable")[:m]])


def train(partitions) -> bytes:
    s4 = []
    a6, a8 = _Acc(), _Acc()
    for i, text in enumerate(partitions):
        if i % STEP4 == 0:
            s4.append(np.unique(codes_of(text, 4)))
        if i % STEPL == 0:
            a6.add(np.unique(codes_of(text, 6)))
            a8.add(np.unique(codes_of(text, 8)))
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(s4))
    stop = grams[isstop]
    rg, rc = grams[~isstop], counts[~isstop]
    dic4 = np.sort(rg[np.argsort(-rc, kind="stable")[:M4]])
    dic6 = a6.top(M6)
    dic8 = a8.top(M8)
    return (len(stop).to_bytes(4, "little") + len(dic4).to_bytes(4, "little")
            + len(dic6).to_bytes(4, "little") + len(dic8).to_bytes(4, "little")
            + stop.astype("<u4").tobytes() + dic4.astype("<u4").tobytes()
            + dic6.astype("<u8").tobytes() + dic8.astype("<u8").tobytes())


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    n4 = int.from_bytes(shared[4:8], "little")
    n6 = int.from_bytes(shared[8:12], "little")
    n8 = int.from_bytes(shared[12:16], "little")
    o = 16
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    d4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64); o += 4 * n4
    d6 = np.frombuffer(shared[o:o + 8 * n6], dtype="<u8").astype(np.uint64); o += 8 * n6
    d8 = np.frombuffer(shared[o:o + 8 * n8], dtype="<u8").astype(np.uint64)
    return stop, d4, d6, d8


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - MB4 - MB6 - MB8) * 8


def _lookup(dic, codes):
    if not len(dic) or not len(codes):
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
    return dic[at] == codes, at


def _bits(dic, codes, m):
    b = np.zeros(m, dtype=bool)
    hit, at = _lookup(dic, codes)
    b[at[hit]] = True
    return np.packbits(b, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop, d4, d6, d8 = split_shared(shared)
    codes = np.unique(codes_of(text, 4))
    hit, _ = _lookup(stop, codes)
    codes = codes[~hit]
    head4 = _bits(d4, codes, M4)
    hit, _ = _lookup(d4, codes)
    codes = codes[~hit]
    head6 = _bits(d6, np.unique(codes_of(text, 6)), M6)
    head8 = _bits(d8, np.unique(codes_of(text, 8)), M8)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return head4 + head6 + head8 + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d4, d6, d8 = split_shared(shared)
        c = (frozenset(s.tolist()),
             {v: i for i, v in enumerate(d4.tolist())},
             {v: i for i, v in enumerate(d6.tolist())},
             {v: i for i, v in enumerate(d8.tolist())},
             _size(shared))
        _CACHE[shared] = c
    stop, dic4, dic6, dic8, size = c
    o8 = MB4 + MB6
    for i in range(len(query) - 7):
        j = dic8.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - 5):
        j = dic6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[MB4 + (j >> 3)] >> (j & 7)) & 1:
            return False
    base = MB4 + MB6 + MB8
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