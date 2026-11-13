# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
DICT_LOW = 0.2
DICT_CAP = 20000
CONST = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1
C8 = 0xC2B2AE3D27D4EB4F
STEP8 = 40
D8_LOW = 0.03
D8_HIGH = 0.90
D8_CAP = 5000
D6_CAP = 5000
C6 = 0xD6E8FEB86659FD93


def h6_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(C6)) >> np.uint64(32)).astype(np.uint32)


def _pick(lists, cap):
    h, hc = np.unique(np.concatenate(lists), return_counts=True)
    n = len(lists)
    m = (hc >= max(2, math.ceil(D8_LOW * n))) & (hc <= D8_HIGH * n)
    h, hc = h[m], hc[m]
    if len(h) > cap:
        h = np.sort(h[np.argsort(-hc, kind="stable")[:cap]])
    return h


def h8_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 7, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(8):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(C8)) >> np.uint64(32)).astype(np.uint32)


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
    s8 = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % STEP8 == 0:
            s8.append(np.unique(h8_of(text)))
            s6.append(np.unique(h6_of(text)))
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
    del sampled
    h = _pick(s8, D8_CAP)
    h6 = _pick(s6, D6_CAP)
    return (np.array([len(stop), len(dg), len(h), len(h6)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes()
            + h.astype("<u4").tobytes() + h6.astype("<u4").tobytes())


# ---------------- shared layout ----------------
def _layout(shared):
    if not shared:
        stop = np.zeros(0, np.uint64)
        dg = np.zeros(0, np.uint64)
        d8 = np.zeros(0, np.uint64)
        d6 = np.zeros(0, np.uint64)
    else:
        ns, nd, n8, n6 = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
        arr = np.frombuffer(shared[16:], dtype="<u4").astype(np.uint64)
        o = 0
        stop = arr[o:o + ns]; o += ns
        dg = arr[o:o + nd]; o += nd
        d8 = arr[o:o + n8]; o += n8
        d6 = arr[o:o + n6]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (len(dg) + len(d8) + len(d6) + 7) // 8
    size = (total - bmb) * 8
    return stop, dg, d8, d6, bmb, size


# ---------------- build ----------------
def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, d8, d6, bmb, size = _layout(shared)
    codes = np.unique(codes_of(text))
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    bm = np.zeros(bmb * 8, dtype=bool)
    hit, at = _member(dg, codes)
    bm[at[hit]] = True
    if len(d8):
        hs = np.unique(h8_of(text)).astype(np.uint64)
        h8, a8 = _member(d8, hs)
        bm[len(dg) + a8[h8]] = True
    if len(d6):
        hs = np.unique(h6_of(text)).astype(np.uint64)
        h6, a6 = _member(d6, hs)
        bm[len(dg) + len(d8) + a6[h6]] = True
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
        stop, dg, d8, d6, bmb, size = _layout(shared)
        nd = len(dg)
        self.d8map = {c: i + nd for i, c in enumerate(d8.tolist())}
        self.d6map = {c: i + nd + len(d8) for i, c in enumerate(d6.tolist())}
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
        if res.d8map:
            for i in range(len(query) - 7):
                code = int.from_bytes(query[i:i + 8], "little")
                idx = res.d8map.get(((code * C8) & MASK) >> 32)
                if idx is not None:
                    out.append(idx)
        if res.d6map:
            for i in range(len(query) - 5):
                code = int.from_bytes(query[i:i + 6], "little")
                idx = res.d6map.get(((code * C6) & MASK) >> 32)
                if idx is not None:
                    out.append(idx)
        bits = tuple(sorted(set(out)))
        _QCACHE[query] = bits
    for b in bits:
        if not (summary[b >> 3] >> (b & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END