# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
DICT_LOW = 0.17
DICT_CAP = 22000
CONST = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


# ---------------- training ----------------
def train(partitions) -> bytes:
    sampled = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
    s = len(sampled)
    if s == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > DICT_CAP:
        dg = np.sort(dg[np.argsort(-dc, kind="stable")[:DICT_CAP]])
    stop = grams[stopm]
    return (np.array([len(stop)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes())


# ---------------- shared layout ----------------
def _layout(shared):
    if not shared:
        stop = np.zeros(0, np.uint64)
        dg = np.zeros(0, np.uint64)
    else:
        ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
        arr = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
        stop, dg = arr[:ns], arr[ns:]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (len(dg) + 7) // 8
    size = (total - bmb) * 8
    return stop, dg, bmb, size


# ---------------- build ----------------
def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, bmb, size = _layout(shared)
    codes = np.unique(codes_of(text))
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    bm = np.zeros(bmb * 8, dtype=bool)
    hit, at = _member(dg, codes)
    bm[at[hit]] = True
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(bm, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


# ---------------- query ----------------
_CACHE = {}


class _Resolver:
    def __init__(self, shared):
        stop, dg, bmb, size = _layout(shared)
        self.stop = frozenset(stop.tolist())
        self.dmap = {c: i for i, c in enumerate(dg.tolist())}
        self.bmb = bmb
        self.size = size
        self.memo = {}

    def bit(self, code):
        r = self.memo.get(code)
        if r is not None:
            return r
        if code in self.stop:
            r = -1
        else:
            idx = self.dmap.get(code)
            if idx is None:
                idx = self.bmb * 8 + ((((code * CONST) & MASK) >> 32) % self.size)
            r = idx
        if len(self.memo) < 2_000_000:
            self.memo[code] = r
        return r


_QCACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    res = _CACHE.get(shared)
    if res is None:
        res = _CACHE[shared] = _Resolver(shared)
        _QCACHE.clear()
    bits = _QCACHE.get(query)
    if bits is None:
        out = []
        for i in range(len(query) - N + 1):
            b = res.bit(int.from_bytes(query[i:i + N], "little"))
            if b >= 0:
                out.append(b)
        bits = tuple(sorted(set(out)))
        _QCACHE[query] = bits
    for b in bits:
        if not (summary[b >> 3] >> (b & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END