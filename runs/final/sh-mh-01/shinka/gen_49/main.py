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
C12 = 0x165667B19E3779F9
STEP8 = 40
D8_LOW = 0.03
D8_HIGH = 0.90
D8_CAP = 8000
D12_CAP = 4000


def _lo(buf, w, n, off=0):
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[off + j:off + j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def h8_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 7, 0)
    c = _lo(buf, w, 8)
    return ((c * np.uint64(C8)) >> np.uint64(32)).astype(np.uint32)


def h12_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 11, 0)
    lo = _lo(buf, w, 8)
    hi = _lo(buf, w, 4, 8)
    h = (lo * np.uint64(C8)) ^ (hi * np.uint64(C12))
    return (h >> np.uint64(32)).astype(np.uint32)


def q12(b: bytes) -> int:
    lo = int.from_bytes(b[:8], "little")
    hi = int.from_bytes(b[8:12], "little")
    return ((((lo * C8) & MASK) ^ ((hi * C12) & MASK)) >> 32)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    return _lo(buf, w, N)


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _pick(lists, cap):
    if not lists:
        return np.zeros(0, np.uint32)
    h, hc = np.unique(np.concatenate(lists), return_counts=True)
    n = len(lists)
    m = (hc >= max(2, math.ceil(D8_LOW * n))) & (hc <= D8_HIGH * n)
    h, hc = h[m], hc[m]
    if len(h) > cap:
        h = np.sort(h[np.argsort(-hc, kind="stable")[:cap]])
    return h


def train(partitions) -> bytes:
    sampled = []
    s8 = []
    s12 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % STEP8 == 0:
            s8.append(np.unique(h8_of(text)))
            s12.append(np.unique(h12_of(text)))
    s = len(sampled)
    if s == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > DICT_CAP:
        dg = np.sort(dg[np.argsort(-dc, kind="stable")[:DICT_CAP]])
    stop = grams[stopm]
    h8 = _pick(s8, D8_CAP)
    del s8
    h12 = _pick(s12, D12_CAP)
    return (np.array([len(stop), len(dg), len(h8), len(h12)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes()
            + h8.astype("<u4").tobytes() + h12.astype("<u4").tobytes())


def _layout(shared):
    z = np.zeros(0, np.uint64)
    if not shared:
        stop = dg = d8 = d12 = z
    else:
        ns, nd, n8, n12 = (int(x) for x in np.frombuffer(shared[:16], dtype="<u4"))
        arr = np.frombuffer(shared[16:], dtype="<u4").astype(np.uint64)
        o = 0
        stop = arr[o:o + ns]; o += ns
        dg = arr[o:o + nd]; o += nd
        d8 = arr[o:o + n8]; o += n8
        d12 = arr[o:o + n12]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (len(dg) + len(d8) + len(d12) + 7) // 8
    size = (total - bmb) * 8
    return stop, dg, d8, d12, bmb, size


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, d8, d12, bmb, size = _layout(shared)
    codes = np.unique(codes_of(text))
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    bm = np.zeros(bmb * 8, dtype=bool)
    hit, at = _member(dg, codes)
    bm[at[hit]] = True
    if len(d8):
        hs = np.unique(h8_of(text)).astype(np.uint64)
        h, a = _member(d8, hs)
        bm[len(dg) + a[h]] = True
    if len(d12):
        hs = np.unique(h12_of(text)).astype(np.uint64)
        h, a = _member(d12, hs)
        bm[len(dg) + len(d8) + a[h]] = True
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(bm, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


class _Resolver:
    def __init__(self, shared):
        stop, dg, d8, d12, bmb, size = _layout(shared)
        nd = len(dg)
        n8 = len(d8)
        self.d8map = {c: i + nd for i, c in enumerate(d8.tolist())}
        self.d12map = {c: i + nd + n8 for i, c in enumerate(d12.tolist())}
        self.stop = frozenset(stop.tolist())
        self.dmap = {c: i for i, c in enumerate(dg.tolist())}
        self.bmb = bmb
        self.size = size

    def bit(self, code):
        if code in self.stop:
            return -1
        idx = self.dmap.get(code)
        if idx is None:
            idx = self.bmb * 8 + ((((code * CONST) & MASK) >> 32) % self.size)
        return idx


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
        if res.d12map:
            for i in range(len(query) - 11):
                idx = res.d12map.get(q12(query[i:i + 12]))
                if idx is not None:
                    out.append(idx)
        bits = tuple(sorted(set(out)))
        _QCACHE[query] = bits
    for b in bits:
        if not (summary[b >> 3] >> (b & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END