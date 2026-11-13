# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1
DMAX = 20000
LOW = 0.07
STEPL = 20
D6 = 0
D8 = 12000
HI = 0.85


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def hn_of(data: bytes, n: int) -> np.ndarray:
    return np.unique((codes_n(data, n) * np.uint64(C)) >> np.uint64(32))


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.bincount(inv, weights=allc).astype(np.int64)
    return ug, uc


class _Counter:
    def __init__(self):
        self.g = np.zeros(0, dtype=np.uint64)
        self.c = np.zeros(0, dtype=np.int64)
        self.buf = []
        self.n = 0

    def add(self, h):
        self.buf.append(h)
        self.n += 1
        if len(self.buf) >= 30:
            self.g, self.c = _merge(self.g, self.c, self.buf)
            self.buf = []
            k = self.c >= 2
            self.g, self.c = self.g[k], self.c[k]

    def pick(self, dmax):
        if self.buf:
            self.g, self.c = _merge(self.g, self.c, self.buf)
            self.buf = []
        if dmax <= 0 or not self.n or not len(self.g):
            return np.zeros(0, dtype=np.uint64)
        ok = (self.c <= HI * self.n) & (self.c >= 3)
        g, cc = self.g[ok], self.c[ok]
        if len(g) > dmax:
            g = g[np.argsort(-cc, kind="stable")[:dmax]]
        return np.sort(g)


def train(partitions) -> bytes:
    sampled = []
    k8 = _Counter()
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_n(text, 4)))
        if i % STEPL == 0:
            k8.add(hn_of(text, 8))
    d6 = np.zeros(0, dtype=np.uint64)
    d8 = k8.pick(D8)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(LOW * len(sampled))
    stop = np.sort(grams[counts >= hi])
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    hdr = b"".join(int(x).to_bytes(4, "little") for x in (len(stop), len(mg), len(d6)))
    return (hdr + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()
            + d6.astype("<u4").tobytes() + d8.astype("<u4").tobytes())


def _parse(shared):
    e = np.zeros(0, dtype=np.uint64)
    if len(shared) < 12:
        return e, e, e, e
    ns = int.from_bytes(shared[:4], "little")
    nd = int.from_bytes(shared[4:8], "little")
    n6 = int.from_bytes(shared[8:12], "little")
    arr = np.frombuffer(shared[12:], dtype="<u4").astype(np.uint64)
    return (arr[:ns], arr[ns:ns + nd], arr[ns + nd:ns + nd + n6],
            arr[ns + nd + n6:])


def _mark(table, h):
    bits = np.zeros(((len(table) + 7) // 8) * 8, dtype=bool)
    if len(table) and len(h):
        at = np.minimum(np.searchsorted(table, h), len(table) - 1)
        bits[at[table[at] == h]] = True
    return np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic, d6, d8 = _parse(shared)
    codes = np.unique(codes_n(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(((len(dic) + 7) // 8) * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        ind = dic[at] == codes
        dbits[at[ind]] = True
        codes = codes[~ind]
    h6 = hn_of(text, 6) if len(d6) else np.zeros(0, dtype=np.uint64)
    head = (np.packbits(dbits, bitorder="little").tobytes()
            + _mark(d6, h6) + _mark(d8, hn_of(text, 8)))
    size = (total - len(head) - 1) * 8
    bits = np.zeros(size, dtype=bool)
    k = 1
    if len(codes):
        k = int(max(1, min(4, round(0.693 * size / len(codes)))))
        hv = codes * np.uint64(C)
        h1 = hv >> np.uint64(32)
        h2 = (hv & np.uint64(0xFFFFFFFF)) | np.uint64(1)
        for i in range(k):
            pos = (h1 + np.uint64(i) * h2) % np.uint64(size)
            bits[pos.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes() + bytes([k])


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        s, d, d6, d8 = _parse(shared)
        m = {g: i for i, g in enumerate(d.tolist())}
        for g in s.tolist():
            m[g] = -1
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        b4 = (len(d) + 7) // 8
        b6 = (len(d6) + 7) // 8
        b8 = (len(d8) + 7) // 8
        m6 = {g: i for i, g in enumerate(d6.tolist())}
        m8 = {g: i for i, g in enumerate(d8.tolist())}
        dbytes = b4 + b6 + b8
        c = (m, dbytes, (total - dbytes - 1) * 8, m6, b4, m8, b4 + b6)
        _CACHE[shared] = c
    m, dbytes, size, m6, o6, m8, o8 = c
    if m8:
        for i in range(len(query) - 7):
            code = int.from_bytes(query[i:i + 8], "little")
            j = m8.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
                return False
    if m6:
        for i in range(len(query) - 5):
            code = int.from_bytes(query[i:i + 6], "little")
            j = m6.get(((code * C) & M64) >> 32)
            if j is not None and not (summary[o6 + (j >> 3)] >> (j & 7)) & 1:
                return False
    k = summary[-1]
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        j = m.get(code)
        if j is not None:
            if j >= 0 and not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        hv = (code * C) & M64
        h1 = hv >> 32
        h2 = (hv & 0xFFFFFFFF) | 1
        for t in range(k):
            p = ((h1 + t * h2) & M64) % size
            if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END