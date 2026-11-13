# EVOLVE-BLOCK-START
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEPL = 20
STOP_FRAC = 0.99
M4 = 19000
M6 = 5500
M8 = 5000
MUL = 0x9E3779B97F4A7C15


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(G, C, g, c):
    ag = np.concatenate([G, g])
    ac = np.concatenate([C, c])
    o = np.argsort(ag, kind="stable")
    ag, ac = ag[o], ac[o]
    if len(ag) == 0:
        return ag, ac
    starts = np.flatnonzero(np.concatenate([[True], ag[1:] != ag[:-1]]))
    return ag[starts], np.add.reduceat(ac, starts)


class _Counter:
    def __init__(self):
        self.G = np.zeros(0, dtype=np.uint64)
        self.C = np.zeros(0, dtype=np.int64)
        self.batch = []
        self.n = 0

    def add(self, arr):
        self.batch.append(arr)
        self.n += 1
        if len(self.batch) >= 20:
            self.flush()
            if len(self.G) > 12_000_000:
                k = self.C >= 2
                self.G, self.C = self.G[k], self.C[k]

    def flush(self):
        if self.batch:
            g, c = np.unique(np.concatenate(self.batch), return_counts=True)
            self.G, self.C = _merge(self.G, self.C, g, c.astype(np.int64))
            self.batch = []

    def best(self, m):
        self.flush()
        n = max(self.n, 1)
        c = self.C.astype(np.float64)
        score = c * (n - c)
        o = np.argsort(-score, kind="stable")[:m]
        o = o[score[o] > 0]
        return np.sort(self.G[o])


def train(partitions) -> bytes:
    s4 = []
    c6 = _Counter()
    c8 = _Counter()
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_n(t, 4)))
        if i % STEPL == 0:
            c6.add(np.unique(codes_n(t, 6)))
            c8.add(np.unique(codes_n(t, 8)))
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    thr = math.ceil(STOP_FRAC * len(s4))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    exact = np.sort(g2[np.argsort(-c2, kind="stable")[:M4]])
    ex6 = c6.best(M6)
    ex8 = c8.best(M8)
    return (struct.pack("<IIII", len(stop), len(exact), len(ex6), len(ex8))
            + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()
            + ex6.astype("<u8").tobytes() + ex8.astype("<u8").tobytes())


def _parse(shared):
    ns, ne, n6, n8 = struct.unpack_from("<IIII", shared, 0)
    off = 16
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64)
    off += 4 * ns
    exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=off).astype(np.uint64)
    off += 4 * ne
    ex6 = np.frombuffer(shared, dtype="<u8", count=n6, offset=off).astype(np.uint64)
    off += 8 * n6
    ex8 = np.frombuffer(shared, dtype="<u8", count=n8, offset=off).astype(np.uint64)
    return stop, exact, ex6, ex8


def _sizes(shared, ne, n6, n8):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    eb = (ne + 7) // 8
    e6 = (n6 + 7) // 8
    e8 = (n8 + 7) // 8
    return eb, e6, e8, (total - eb - e6 - e8) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _bits(sorted_arr, codes, nbytes):
    inn, at = _member(sorted_arr, codes)
    b = np.zeros(nbytes * 8, dtype=bool)
    b[at[inn]] = True
    return np.packbits(b, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, ex6, ex8 = _parse(shared)
    eb, e6, e8, bsize = _sizes(shared, len(exact), len(ex6), len(ex8))
    codes = np.unique(codes_n(text, 4))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    ine, _ = _member(exact, codes)
    p4 = _bits(exact, codes, eb)
    p6 = _bits(ex6, np.unique(codes_n(text, 6)), e6)
    p8 = _bits(ex8, np.unique(codes_n(text, 8)), e8)
    rest = codes[~ine]
    bbits = np.zeros(bsize, dtype=bool)
    if len(rest):
        pos = ((rest * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(bsize)
        bbits[pos.astype(np.int64)] = True
    return p4 + p6 + p8 + np.packbits(bbits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, exact, ex6, ex8 = _parse(shared)
        eb, e6, e8, bsize = _sizes(shared, len(exact), len(ex6), len(ex8))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(exact.tolist())},
             {g: i for i, g in enumerate(ex6.tolist())},
             {g: i for i, g in enumerate(ex8.tolist())}, eb, e6, e8, bsize)
        _CACHE[shared] = c
    stop, idx, idx6, idx8, eb, e6, e8, bsize = c
    o8 = eb + e6
    for i in range(len(query) - 7):
        j = idx8.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None and not (summary[o8 + (j >> 3)] >> (j & 7)) & 1:
            return False
    for i in range(len(query) - 5):
        j = idx6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[eb + (j >> 3)] >> (j & 7)) & 1:
            return False
    M64 = (1 << 64) - 1
    base = eb + e6 + e8
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = idx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        else:
            p = (((code * MUL) & M64) >> 32) % bsize
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END