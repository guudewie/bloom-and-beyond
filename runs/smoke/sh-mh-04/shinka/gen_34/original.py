# EVOLVE-BLOCK-START
import math
import zlib
import bz2

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.98
VMAX = 120000
VMIN_FRAC = 0.004
TRACK_CAP_FRAC = 0.5
HC = 0x9E3779B97F4A7C15
HC2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
HDR = 8


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _delta(a):
    a = a.astype(np.uint32)
    if len(a) == 0:
        return b""
    return np.diff(a, prepend=np.uint32(0)).astype("<u4").tobytes()


def _undelta(b):
    d = np.frombuffer(b, dtype="<u4").astype(np.uint64)
    return (np.cumsum(d) & np.uint64(0xFFFFFFFF)).astype(np.uint64)


def train(partitions) -> bytes:
    acc = []
    n = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            acc.append(np.unique(codes_of(t)))
            n += 1
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(acc), return_counts=True)
    frac = counts / n
    stop = np.sort(grams[frac >= STOP_T])
    cand = (frac < STOP_T) & (frac >= VMIN_FRAC)
    cg, cf = grams[cand], frac[cand]
    order = np.argsort(-cf, kind="stable")[:VMAX]
    tg = cg[order]
    tb = np.floor(np.log2(cf[order]) * 4).astype(np.int64)
    tracked = tg[np.lexsort((tg, -tb))]
    hdr = np.array([len(stop), len(tracked)], dtype="<u4").tobytes()
    return zlib.compress(hdr + _delta(stop) + _delta(tracked), 9)


class Shared:
    def __init__(self, shared):
        if len(shared) < 8:
            self.stop = np.zeros(0, np.uint64)
            self.trs = np.zeros(0, np.uint64)
            self.trank = np.zeros(0, np.int64)
            self.sset = frozenset()
            self.tdict = {}
        else:
            raw = zlib.decompress(shared)
            ns, nt = np.frombuffer(raw[:8], dtype="<u4").tolist()
            self.stop = _undelta(raw[8:8 + 4 * ns])
            tr = _undelta(raw[8 + 4 * ns:8 + 4 * ns + 4 * nt])
            srt = np.argsort(tr, kind="stable")
            self.trs = tr[srt]
            self.trank = srt.astype(np.int64)
            self.sset = frozenset(self.stop.tolist())
            self.tdict = {c: i for i, c in enumerate(tr.tolist())}
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


_CACHE = {}


def get_shared(shared):
    s = _CACHE.get(shared)
    if s is None:
        s = Shared(shared)
        _CACHE[shared] = s
    return s


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _compress(raw):
    a = zlib.compress(raw, 9)
    b = bz2.compress(raw, 9)
    return (1, b) if len(b) < len(a) else (0, a)


def _bitmap_tier(full, nt, cap):
    def comp(k):
        if k == 0:
            return (0, b"")
        return _compress(np.packbits(full[:k], bitorder="little").tobytes())
    flag, blob = comp(nt)
    if len(blob) <= cap:
        return nt, flag, blob
    lo, hi = 0, nt
    best = (0, b"")
    while hi - lo > 256:
        mid = ((lo + hi) // 2) // 8 * 8
        if mid <= lo:
            break
        fb = comp(mid)
        if len(fb[1]) <= cap:
            lo, best = mid, fb
        else:
            hi = mid
    return lo, best[0], best[1]


def _bloom_tier(codes, nbytes):
    bsize = max(nbytes, 0) * 8
    nh = 1
    if len(codes) and bsize > 0:
        nh = max(1, min(6, int(round(math.log(2) * bsize / len(codes)))))
    bits = np.zeros(bsize, dtype=bool)
    if len(codes) and bsize > 0:
        h1 = (codes * np.uint64(HC)) >> np.uint64(32)
        h2 = ((codes * np.uint64(HC2)) >> np.uint64(32)) | np.uint64(1)
        for j in range(nh):
            pos = (h1 + np.uint64(j) * h2) % np.uint64(bsize)
            bits[pos.astype(np.int64)] = True
    return nh, np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes = b"") -> bytes:
    S = get_shared(shared)
    nt = len(S.trs)
    codes = np.unique(codes_of(text))
    isstop, _ = _member(S.stop, codes)
    codes = codes[~isstop]
    hit, at = _member(S.trs, codes)
    ranks = S.trank[at[hit]] if hit.any() else np.zeros(0, np.int64)
    rcodes = codes[hit]
    rest = codes[~hit]
    full = np.zeros(max(nt, 1), dtype=bool)
    if len(ranks):
        full[ranks] = True
    k, flag, blob = _bitmap_tier(full, nt, int(S.total * TRACK_CAP_FRAC))
    extra = rcodes[ranks >= k] if len(ranks) else rcodes
    bcodes = np.concatenate([rest, extra]) if len(extra) else rest
    nh, bloom = _bloom_tier(bcodes, S.total - HDR - len(blob))
    hdr = (int(k).to_bytes(4, "little") + len(blob).to_bytes(2, "little")
           + bytes([nh, flag]))
    return hdr + blob + bloom


_SUM = {}


def decode(summary):
    r = _SUM.get(summary)
    if r is None:
        k = int.from_bytes(summary[0:4], "little")
        L = int.from_bytes(summary[4:6], "little")
        nh, flag = summary[6], summary[7]
        tb = b""
        if L:
            data = summary[HDR:HDR + L]
            tb = bz2.decompress(data) if flag == 1 else zlib.decompress(data)
        boff = HDR + L
        r = (k, tb, boff, (len(summary) - boff) * 8, nh)
        _SUM[summary] = r
    return r


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if len(query) < N:
        return True
    S = get_shared(shared)
    sset, tdict = S.sset, S.tdict
    k, tb, boff, bsize, nh = decode(summary)
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        if c in sset:
            continue
        idx = tdict.get(c)
        if idx is not None and idx < k:
            if not (tb[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        if bsize <= 0:
            continue
        h1 = ((c * HC) & M64) >> 32
        h2 = (((c * HC2) & M64) >> 32) | 1
        for j in range(nh):
            p = (h1 + j * h2) % bsize
            if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END