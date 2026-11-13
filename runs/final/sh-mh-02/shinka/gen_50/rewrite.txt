# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEPL = 20
THRESHOLD = 0.9
LOW = 0.08
D4 = 12000
D8 = 10000
D6 = 6000
HI8 = 0.85
C1 = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def hn_of(data, n):
    return np.unique((codes_of(data, n) * np.uint64(C1)) >> np.uint64(32))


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
        if len(self.buf) >= 25:
            self.g, self.c = _merge(self.g, self.c, self.buf)
            self.buf = []
            k = self.c >= 2
            self.g, self.c = self.g[k], self.c[k]

    def pick(self, dmax):
        if self.buf:
            self.g, self.c = _merge(self.g, self.c, self.buf)
            self.buf = []
        if not self.n or not len(self.g):
            return np.zeros(0, dtype=np.uint64)
        ok = (self.c <= HI8 * self.n) & (self.c >= 3)
        g, cc = self.g[ok], self.c[ok]
        if len(g) > dmax:
            g = g[np.argsort(-cc, kind="stable")[:dmax]]
        return np.sort(g)


def train(partitions) -> bytes:
    s4 = []
    k8 = _Counter()
    k6 = _Counter()
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(t, 4)))
        if i % STEPL == 0:
            k8.add(hn_of(t, 8))
            k6.add(hn_of(t, 6))
    d8 = k8.pick(D8)
    d6 = k6.pick(D6)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    ns = len(s4)
    hi = math.ceil(THRESHOLD * ns)
    lo = math.ceil(LOW * ns)
    stop = np.sort(grams[counts >= hi])
    mid = (counts >= lo) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > D4:
        mg = mg[np.argsort(-mc, kind="stable")[:D4]]
    mg = np.sort(mg)
    head = np.array([len(stop), len(mg), len(d8), len(d6)], dtype="<u4")
    return np.concatenate([head, stop.astype("<u4"), mg.astype("<u4"),
                           d8.astype("<u4"), d6.astype("<u4")]).astype("<u4").tobytes()


def _layout(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    e = np.zeros(0, dtype=np.uint64)
    if len(arr) < 4:
        stop = dic = d8 = d6 = e
    else:
        a, b, c, d = (int(x) for x in arr[:4])
        o = 4
        stop = arr[o:o + a]; o += a
        dic = arr[o:o + b]; o += b
        d8 = arr[o:o + c]; o += c
        d6 = arr[o:o + d]
    b4 = (len(dic) + 7) // 8
    b8 = (len(d8) + 7) // 8
    b6 = (len(d6) + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - b4 - b8 - b6) * 8
    return stop, dic, d8, d6, b4, b8, b6, size


def _remove(codes, table):
    if len(table) == 0 or len(codes) == 0:
        return codes, np.zeros(0, dtype=np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return codes[~hit], at[hit]


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, d8, d6, b4, b8, b6, size = _layout(shared)
    codes = np.unique(codes_of(text, 4))
    codes, _ = _remove(codes, stop)
    bits4 = np.zeros(b4 * 8, dtype=bool)
    codes, idx = _remove(codes, dic)
    bits4[idx] = True
    bits8 = np.zeros(b8 * 8, dtype=bool)
    _, idx8 = _remove(hn_of(text, 8), d8)
    bits8[idx8] = True
    bits6 = np.zeros(b6 * 8, dtype=bool)
    _, idx6 = _remove(hn_of(text, 6), d6)
    bits6[idx6] = True
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(bits4, bitorder="little").tobytes()
            + np.packbits(bits8, bitorder="little").tobytes()
            + np.packbits(bits6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic, d8, d6, b4, b8, b6, size = _layout(shared)
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())},
             {g: i for i, g in enumerate(d8.tolist())},
             {g: i for i, g in enumerate(d6.tolist())}, b4, b8, b6, size)
        _CACHE[shared] = c
    stop, dic, d8, d6, b4, b8, b6, size = c
    if d8:
        for i in range(len(query) - 7):
            h = ((int.from_bytes(query[i:i + 8], "little") * C1) & M64) >> 32
            j = d8.get(h)
            if j is not None and not (summary[b4 + (j >> 3)] >> (j & 7)) & 1:
                return False
    if d6:
        o6 = b4 + b8
        for i in range(len(query) - 5):
            h = ((int.from_bytes(query[i:i + 6], "little") * C1) & M64) >> 32
            j = d6.get(h)
            if j is not None and not (summary[o6 + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = b4 + b8 + b6
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) & M64) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END