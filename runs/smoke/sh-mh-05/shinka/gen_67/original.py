# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
DLOW = 0.12
DMAX = 28000
HASH = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stopm = counts >= math.ceil(THRESHOLD * n)
    stop = grams[stopm]
    mid = (~stopm) & (counts >= max(1, math.ceil(DLOW * n)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    header = np.array([len(stop), len(mg), 1], dtype="<u4").tobytes()
    return header + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()


class Layout:
    def __init__(self, shared: bytes):
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        if shared:
            h = np.frombuffer(shared[:12], dtype="<u4")
            ns, nd = int(h[0]), int(h[1])
            arr = np.frombuffer(shared[12:], dtype="<u4")
            self.stop = arr[:ns].astype(np.uint64)
            self.dic = arr[ns:ns + nd].astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dic = np.zeros(0, np.uint64)
        self.dbytes = (len(self.dic) + 7) // 8
        self.bloom_bits = (self.total - self.dbytes) * 8
        self._stopset = None
        self._dicmap = None

    def query_tables(self):
        if self._stopset is None:
            self._stopset = frozenset(self.stop.tolist())
            self._dicmap = {c: i for i, c in enumerate(self.dic.tolist())}
        return self._stopset, self._dicmap


_LAYOUTS = {}


def layout_of(shared: bytes) -> Layout:
    lay = _LAYOUTS.get(shared)
    if lay is None:
        lay = Layout(shared)
        _LAYOUTS[shared] = lay
    return lay


def _remove(codes, table):
    if not len(table) or not len(codes):
        return codes, np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return codes[~hit], hit, at


def build(text: bytes, shared: bytes = b"") -> bytes:
    lay = layout_of(shared)
    codes = np.unique(codes_of(text))
    codes, _, _ = _remove(codes, lay.stop)
    dbits = np.zeros(lay.dbytes * 8, dtype=bool)
    if len(lay.dic) and len(codes):
        at = np.minimum(np.searchsorted(lay.dic, codes), len(lay.dic) - 1)
        hit = lay.dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(lay.bloom_bits, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(HASH)) >> np.uint64(32)) % np.uint64(lay.bloom_bits)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    lay = layout_of(shared)
    stop, dic = lay.query_tables()
    dbytes, size = lay.dbytes, lay.bloom_bits
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * HASH) % (1 << 64)) >> 32) % size
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END