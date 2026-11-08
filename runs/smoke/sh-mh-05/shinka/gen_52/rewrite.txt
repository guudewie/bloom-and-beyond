# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.95
DLOW = 0.15
DMAX4 = 22000
D5LOW, D5HIGH = 0.20, 0.80
DMAX5 = 6000
HASH = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _pick_dict(grams, counts, lo, hi, cap):
    m = (counts >= lo) & (counts < hi)
    g, c = grams[m], counts[m]
    if len(g) > cap:
        g = g[np.argsort(-c, kind="stable")[:cap]]
    return np.sort(g)


def train(partitions) -> bytes:
    s4, s5 = [], []
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_of(t, 4)))
            s5.append(np.unique(codes_of(t, 5)))
    if not s4:
        return b""
    n = len(s4)
    g4, c4 = np.unique(np.concatenate(s4), return_counts=True)
    stopm = c4 >= math.ceil(THRESHOLD * n)
    stop = g4[stopm]
    dic4 = _pick_dict(g4, c4, max(1, math.ceil(DLOW * n)), math.ceil(THRESHOLD * n), DMAX4)
    del s4
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    dic5 = _pick_dict(g5, c5, max(1, math.ceil(D5LOW * n)), math.ceil(D5HIGH * n) + 1, DMAX5)
    header = np.array([len(stop), len(dic4), len(dic5)], dtype="<u4").tobytes()
    return (header + stop.astype("<u4").tobytes() + dic4.astype("<u4").tobytes()
            + dic5.astype("<u8").tobytes())


class Layout:
    def __init__(self, shared: bytes):
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        if shared:
            h = np.frombuffer(shared[:12], dtype="<u4")
            ns, n4, n5 = int(h[0]), int(h[1]), int(h[2])
            o = 12
            self.stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
            o += 4 * ns
            self.dic4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64)
            o += 4 * n4
            self.dic5 = np.frombuffer(shared[o:o + 8 * n5], dtype="<u8").astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dic4 = np.zeros(0, np.uint64)
            self.dic5 = np.zeros(0, np.uint64)
        self.d4bytes = (len(self.dic4) + 7) // 8
        self.d5bytes = (len(self.dic5) + 7) // 8
        self.bloom_off = self.d4bytes + self.d5bytes
        self.bloom_bits = (self.total - self.bloom_off) * 8
        self._q = None

    def query_tables(self):
        if self._q is None:
            self._q = (frozenset(self.stop.tolist()),
                       {c: i for i, c in enumerate(self.dic4.tolist())},
                       {c: i for i, c in enumerate(self.dic5.tolist())})
        return self._q


_LAYOUTS = {}


def layout_of(shared: bytes) -> Layout:
    lay = _LAYOUTS.get(shared)
    if lay is None:
        lay = Layout(shared)
        _LAYOUTS[shared] = lay
    return lay


def _mark(codes, table, nbytes):
    bits = np.zeros(nbytes * 8, dtype=bool)
    if len(table) and len(codes):
        at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
        hit = table[at] == codes
        bits[at[hit]] = True
        return bits, codes[~hit]
    return bits, codes


def build(text: bytes, shared: bytes = b"") -> bytes:
    lay = layout_of(shared)
    codes = np.unique(codes_of(text, 4))
    if len(lay.stop) and len(codes):
        at = np.minimum(np.searchsorted(lay.stop, codes), len(lay.stop) - 1)
        codes = codes[lay.stop[at] != codes]
    d4, codes = _mark(codes, lay.dic4, lay.d4bytes)
    d5, _ = _mark(np.unique(codes_of(text, 5)), lay.dic5, lay.d5bytes)
    bits = np.zeros(lay.bloom_bits, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(HASH)) >> np.uint64(32)) % np.uint64(lay.bloom_bits)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(d4, bitorder="little").tobytes()
            + np.packbits(d5, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    lay = layout_of(shared)
    stop, dic4, dic5 = lay.query_tables()
    off5, boff, size = lay.d4bytes, lay.bloom_off, lay.bloom_bits
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic4.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * HASH) % (1 << 64)) >> 32) % size
        if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
            return False
    if dic5:
        for i in range(len(query) - 4):
            j = dic5.get(int.from_bytes(query[i:i + 5], "little"))
            if j is not None and not (summary[off5 + (j >> 3)] >> (j & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END