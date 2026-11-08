# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
DLOW = 0.15
DMAX = 24000
HASH = 0x9E3779B97F4A7C15
VERSION = 2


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
    header = np.array([len(stop), len(mg), VERSION], dtype="<u4").tobytes()
    return header + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()


class Codec:
    """Stop-list -> skipped; dictionary gram -> exact bit; other -> Bloom bit."""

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
        self.size = (self.total - self.dbytes) * 8
        self._stopset = None
        self._dicmap = None

    @staticmethod
    def _lookup(table, codes):
        if not len(table) or not len(codes):
            return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
        at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
        return table[at] == codes, at

    def encode(self, text: bytes) -> bytes:
        codes = np.unique(codes_of(text))
        hit, _ = self._lookup(self.stop, codes)
        codes = codes[~hit]
        dbits = np.zeros(self.dbytes * 8, dtype=bool)
        hit, at = self._lookup(self.dic, codes)
        dbits[at[hit]] = True
        codes = codes[~hit]
        bits = np.zeros(self.size, dtype=bool)
        if len(codes):
            pos = ((codes * np.uint64(HASH)) >> np.uint64(32)) % np.uint64(self.size)
            bits[pos.astype(np.int64)] = True
        return (np.packbits(dbits, bitorder="little").tobytes()
                + np.packbits(bits, bitorder="little").tobytes())

    def _route(self, code):
        """Bit index in summary for a gram, or None if uninformative."""
        if code in self._stopset:
            return None
        j = self._dicmap.get(code)
        if j is not None:
            return j
        p = (((code * HASH) % (1 << 64)) >> 32) % self.size
        return self.dbytes * 8 + p

    def test(self, summary: bytes, query: bytes) -> bool:
        if self._stopset is None:
            self._stopset = frozenset(self.stop.tolist())
            self._dicmap = {c: i for i, c in enumerate(self.dic.tolist())}
        for i in range(len(query) - N + 1):
            b = self._route(int.from_bytes(query[i:i + N], "little"))
            if b is None:
                continue
            if not (summary[b >> 3] >> (b & 7)) & 1:
                return False
        return True


_CODECS = {}


def codec_of(shared: bytes) -> Codec:
    c = _CODECS.get(shared)
    if c is None:
        c = Codec(shared)
        _CODECS[shared] = c
    return c


def build(text: bytes, shared: bytes = b"") -> bytes:
    return codec_of(shared).encode(text)


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    return codec_of(shared).test(summary, query)
# EVOLVE-BLOCK-END