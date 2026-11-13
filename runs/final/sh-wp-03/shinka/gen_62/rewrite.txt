# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.12
STOPT = 0.95
MAXF = 24000
M5 = 4000
STEP5 = 50
LO5, HI5 = 0.15, 0.90
C = 0x9E3779B97F4A7C15


def grams_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _top(grams, counts, lo, hi, cap):
    ok = (counts >= lo) & (counts < hi)
    g, c = grams[ok], counts[ok]
    if len(g) > cap:
        g = g[np.argsort(-c, kind="stable")[:cap]]
    return np.sort(g)


def train(partitions) -> bytes:
    s4, s5 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(grams_of(text, 4)))
        if i % STEP5 == 0:
            s5.append(np.unique(grams_of(text, 5)))
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    n5 = len(s5)
    del s5
    g5 = _top(g5, c5, math.ceil(LO5 * n5), math.ceil(HI5 * n5), M5)
    g4, c4 = np.unique(np.concatenate(s4), return_counts=True)
    n4 = len(s4)
    del s4
    hi = math.ceil(STOPT * n4)
    sl = np.sort(g4[c4 >= hi])
    ex = _top(g4, c4, math.ceil(THRESHOLD * n4), hi, MAXF)
    return (np.array([len(sl), len(ex), len(g5)], dtype="<u4").tobytes()
            + sl.astype("<u4").tobytes() + ex.astype("<u4").tobytes()
            + g5.astype("<u8").tobytes())


class Layout:
    def __init__(self, shared: bytes):
        if shared:
            a, b, c = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
            p = 12
            self.sl = np.frombuffer(shared[p:p + 4 * a], dtype="<u4").astype(np.uint64); p += 4 * a
            self.ex = np.frombuffer(shared[p:p + 4 * b], dtype="<u4").astype(np.uint64); p += 4 * b
            self.g5 = np.frombuffer(shared[p:p + 8 * c], dtype="<u8").astype(np.uint64)
        else:
            z = np.zeros(0, np.uint64)
            self.sl, self.ex, self.g5 = z, z, z
        self.eb = (len(self.ex) + 7) // 8
        self.e5 = (len(self.g5) + 7) // 8
        self.bloom_bytes = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - self.eb - self.e5
        self.size = self.bloom_bytes * 8
        self.off_bloom = self.eb
        self.off5 = self.eb + self.bloom_bytes
        self._dicts = None

    def dicts(self):
        if self._dicts is None:
            self._dicts = (frozenset(self.sl.tolist()),
                           {c: i for i, c in enumerate(self.ex.tolist())},
                           {c: i for i, c in enumerate(self.g5.tolist())})
        return self._dicts


def _member_bits(codes, keys):
    bits = np.zeros(((len(keys) + 7) // 8) * 8, dtype=bool)
    if len(keys) and len(codes):
        at = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
        hit = keys[at] == codes
        bits[at[hit]] = True
        return bits, codes[~hit]
    return bits, codes


def build(text: bytes, shared: bytes) -> bytes:
    L = Layout(shared)
    bits5, _ = _member_bits(np.unique(grams_of(text, 5)), L.g5)
    codes = np.unique(grams_of(text, 4))
    if len(L.sl) and len(codes):
        at = np.minimum(np.searchsorted(L.sl, codes), len(L.sl) - 1)
        codes = codes[L.sl[at] != codes]
    exact, codes = _member_bits(codes, L.ex)
    bloom = np.zeros(L.size, dtype=bool)
    pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(L.size)
    bloom[pos.astype(np.int64)] = True
    return (np.packbits(exact, bitorder="little").tobytes()
            + np.packbits(bloom, bitorder="little").tobytes()
            + np.packbits(bits5, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    L = _CACHE.get(shared)
    if L is None:
        L = Layout(shared)
        _CACHE[shared] = L
    sls, ex, d5 = L.dicts()
    off5 = L.off5
    for i in range(len(query) - 4):
        idx = d5.get(int.from_bytes(query[i:i + 5], "little"))
        if idx is not None and not (summary[off5 + (idx >> 3)] >> (idx & 7)) & 1:
            return False
    rest = []
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in sls:
            continue
        idx = ex.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
        else:
            rest.append(code)
    size, ob = L.size, L.off_bloom
    for code in rest:
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[ob + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END