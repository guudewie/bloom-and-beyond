# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.97
DLOW4 = 0.15
D4MAX = 16000
D5LOW = 0.12
D5HIGH = 0.85
D5MAX = 14000
HASH = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(acc, batch):
    g, c = np.unique(np.concatenate(batch), return_counts=True)
    if acc is None:
        return g, c
    ag, ac = acc
    allg = np.concatenate([ag, g])
    allc = np.concatenate([ac, c])
    ug, inv = np.unique(allg, return_inverse=True)
    uc = np.zeros(len(ug), dtype=np.int64)
    np.add.at(uc, inv, allc)
    return ug, uc


def train(partitions) -> bytes:
    acc4 = acc5 = None
    b4, b5 = [], []
    n = 0
    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        n += 1
        b4.append(np.unique(codes_of(t, 4)))
        b5.append(np.unique(codes_of(t, 5)))
        if len(b4) >= 40:
            acc4 = _merge(acc4, b4)
            acc5 = _merge(acc5, b5)
            b4, b5 = [], []
    if b4:
        acc4 = _merge(acc4, b4)
        acc5 = _merge(acc5, b5)
    if n == 0:
        return b""
    grams, counts = acc4
    stopm = counts >= math.ceil(THRESHOLD * n)
    stop = grams[stopm]
    mid = (~stopm) & (counts >= max(1, math.ceil(DLOW4 * n)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > D4MAX:
        mg = mg[np.argsort(-mc, kind="stable")[:D4MAX]]
    mg = np.sort(mg)
    g5, c5 = acc5
    m5 = (c5 >= max(1, math.ceil(D5LOW * n))) & (c5 <= D5HIGH * n)
    fg, fc = g5[m5], c5[m5]
    if len(fg) > D5MAX:
        fg = fg[np.argsort(-fc, kind="stable")[:D5MAX]]
    fg = np.sort(fg)
    header = np.array([len(stop), len(mg), len(fg)], dtype="<u4").tobytes()
    return (header + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()
            + fg.astype("<u8").tobytes())


class Layout:
    def __init__(self, shared: bytes):
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        if shared:
            h = np.frombuffer(shared[:12], dtype="<u4")
            ns, nd, n5 = int(h[0]), int(h[1]), int(h[2])
            arr = np.frombuffer(shared[12:12 + 4 * (ns + nd)], dtype="<u4")
            self.stop = arr[:ns].astype(np.uint64)
            self.dic = arr[ns:ns + nd].astype(np.uint64)
            off = 12 + 4 * (ns + nd)
            self.dic5 = np.frombuffer(shared[off:off + 8 * n5], dtype="<u8").astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dic = np.zeros(0, np.uint64)
            self.dic5 = np.zeros(0, np.uint64)
        self.dbytes = (len(self.dic) + 7) // 8
        self.d5bytes = (len(self.dic5) + 7) // 8
        self.bloom_bits = (self.total - self.dbytes - self.d5bytes) * 8
        self._t = None

    def query_tables(self):
        if self._t is None:
            self._t = (frozenset(self.stop.tolist()),
                       {c: i for i, c in enumerate(self.dic.tolist())},
                       {c: i for i, c in enumerate(self.dic5.tolist())})
        return self._t


_LAYOUTS = {}


def layout_of(shared: bytes) -> Layout:
    lay = _LAYOUTS.get(shared)
    if lay is None:
        lay = Layout(shared)
        _LAYOUTS[shared] = lay
    return lay


def _mark(dic, codes, nbits):
    bits = np.zeros(nbits, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        bits[at[hit]] = True
    return bits, hit


def build(text: bytes, shared: bytes = b"") -> bytes:
    lay = layout_of(shared)
    codes = np.unique(codes_of(text, 4))
    if len(lay.stop) and len(codes):
        at = np.minimum(np.searchsorted(lay.stop, codes), len(lay.stop) - 1)
        codes = codes[lay.stop[at] != codes]
    dbits, hit = _mark(lay.dic, codes, lay.dbytes * 8)
    codes = codes[~hit]
    c5 = np.unique(codes_of(text, 5))
    d5bits, _ = _mark(lay.dic5, c5, lay.d5bytes * 8)
    bits = np.zeros(lay.bloom_bits, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(HASH)) >> np.uint64(32)) % np.uint64(lay.bloom_bits)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(d5bits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    lay = layout_of(shared)
    stop, dic, dic5 = lay.query_tables()
    dbytes, size = lay.dbytes, lay.bloom_bits
    b5 = dbytes
    bb = dbytes + lay.d5bytes
    for i in range(len(query) - 4 + 1):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * HASH) % (1 << 64)) >> 32) % size
        if not (summary[bb + (p >> 3)] >> (p & 7)) & 1:
            return False
    if dic5:
        for i in range(len(query) - 5 + 1):
            j = dic5.get(int.from_bytes(query[i:i + 5], "little"))
            if j is not None and not (summary[b5 + (j >> 3)] >> (j & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END