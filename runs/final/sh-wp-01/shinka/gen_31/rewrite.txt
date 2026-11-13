# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
LEVELS = ((8, 8000, 20), (6, 10000, 20))  # (n, dict size, sample step)
M4 = 14000
STEP4 = 10


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


class Counter:
    def __init__(self, n):
        self.n = n
        self.g = np.zeros(0, dtype=np.uint64)
        self.c = np.zeros(0, dtype=np.int64)
        self.pend = []
        self.seen = 0

    def add(self, text):
        self.pend.append(np.unique(codes_of(text, self.n)))
        self.seen += 1
        if len(self.pend) >= 20:
            self.flush(prune=True)

    def flush(self, prune=False):
        if not self.pend:
            return
        allg = np.concatenate([self.g] + self.pend)
        allc = np.concatenate([self.c] + [np.ones(len(p), dtype=np.int64) for p in self.pend])
        u, inv = np.unique(allg, return_inverse=True)
        self.c = np.bincount(inv.ravel(), weights=allc).astype(np.int64)
        self.g = u
        self.pend = []
        if prune:
            keep = self.c >= max(2, int(0.01 * self.seen))
            self.g, self.c = self.g[keep], self.c[keep]

    def top(self, m):
        self.flush()
        ok = self.c < THRESHOLD * max(self.seen, 1)
        g, c = self.g[ok], self.c[ok]
        return np.sort(g[np.argsort(-c, kind="stable")[:m]])


def train(partitions) -> bytes:
    s4 = []
    counters = [Counter(n) for n, _, _ in LEVELS]
    for i, text in enumerate(partitions):
        if i % STEP4 == 0:
            s4.append(np.unique(codes_of(text, 4)))
        for (n, m, step), ctr in zip(LEVELS, counters):
            if i % step == 0:
                ctr.add(text)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(s4))
    stop = grams[isstop]
    rg, rc = grams[~isstop], counts[~isstop]
    d4 = np.sort(rg[np.argsort(-rc, kind="stable")[:M4]])
    dics = [ctr.top(m) for (n, m, _), ctr in zip(LEVELS, counters)]
    out = len(stop).to_bytes(4, "little") + len(d4).to_bytes(4, "little")
    for d in dics:
        out += len(d).to_bytes(4, "little")
    out += stop.astype("<u4").tobytes() + d4.astype("<u4").tobytes()
    for d in dics:
        out += d.astype("<u8").tobytes()
    return out


def split_shared(shared):
    ns = int.from_bytes(shared[:4], "little")
    n4 = int.from_bytes(shared[4:8], "little")
    lens = [int.from_bytes(shared[8 + 4 * k:12 + 4 * k], "little") for k in range(len(LEVELS))]
    o = 8 + 4 * len(LEVELS)
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    d4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64); o += 4 * n4
    dics = []
    for L in lens:
        dics.append(np.frombuffer(shared[o:o + 8 * L], dtype="<u8")); o += 8 * L
    return stop, d4, dics


def _layout(shared):
    offs = []
    o = M4 // 8
    for _, m, _ in LEVELS:
        offs.append(o)
        o += m // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - o) * 8
    return offs, o, size


def _lookup(dic, codes):
    if not len(dic) or not len(codes):
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
    return dic[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    offs, base, size = _layout(shared)
    stop, d4, dics = split_shared(shared)
    codes = np.unique(codes_of(text, 4))
    hit, _ = _lookup(stop, codes)
    codes = codes[~hit]
    b4 = np.zeros(M4, dtype=bool)
    hit, at = _lookup(d4, codes)
    b4[at[hit]] = True
    codes = codes[~hit]
    parts = [np.packbits(b4, bitorder="little").tobytes()]
    for (n, m, _), d in zip(LEVELS, dics):
        b = np.zeros(m, dtype=bool)
        c = np.unique(codes_of(text, n))
        hit, at = _lookup(d, c)
        b[at[hit]] = True
        parts.append(np.packbits(b, bitorder="little").tobytes())
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    parts.append(np.packbits(bits, bitorder="little").tobytes())
    return b"".join(parts)


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, d4, dics = split_shared(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(d4.tolist())},
                          [{c: i for i, c in enumerate(d.tolist())} for d in dics],
                          _layout(shared))
    stop, dic4, dics, (offs, base, size) = _CACHE[shared]
    for (n, _, _), dic, off in zip(LEVELS, dics, offs):
        for i in range(len(query) - n + 1):
            j = dic.get(int.from_bytes(query[i:i + n], "little"))
            if j is not None and not (summary[off + (j >> 3)] >> (j & 7)) & 1:
                return False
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